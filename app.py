import streamlit as st
import numpy as np
import joblib
import chess
from pathlib import Path

st.set_page_config(
    page_title="Chess Position Evaluation",
    page_icon="♟️",
    layout="wide"
)

MODEL_PATH = Path(__file__).parent / "chess_extra_trees_model.joblib"
CLASS_NAMES = ["Black Winning", "Balanced", "White Winning"]

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Keep chess_extra_trees_model.joblib "
            "in the same folder as app.py."
        )
    return joblib.load(MODEL_PATH)

# Cell 4 — Improved feature extraction (the second method)

PIECES = "PNBRQKpnbrqk"

PIECE_VALUES = {
    "P": 1, "N": 3, "B": 3,
    "R": 5, "Q": 9, "K": 0,
    "p": 1, "n": 3, "b": 3,
    "r": 5, "q": 9, "k": 0
}

def extract_features(fen):

    parts = fen.split()
    rows = parts[0].split("/")

    board = []

    for row in rows:
        current_row = []

        for char in row:
            if char.isdigit():
                current_row.extend(["."] * int(char))
            else:
                current_row.append(char)

        board.append(current_row)

    if len(board) != 8 or any(len(row) != 8 for row in board):
        raise ValueError("Invalid FEN board")

    features = []

    # 1. One-hot board encoding: 12 pieces x 64 squares
    for piece in PIECES:
        for r in range(8):
            for c in range(8):
                features.append(int(board[r][c] == piece))

    # 2. Piece counts
    counts = {
        piece: sum(row.count(piece) for row in board)
        for piece in PIECES
    }

    for piece in PIECES:
        features.append(counts[piece])

    # 3. Material balance
    white_material = (
        counts["P"] + 3*counts["N"] + 3*counts["B"]
        + 5*counts["R"] + 9*counts["Q"]
    )

    black_material = (
        counts["p"] + 3*counts["n"] + 3*counts["b"]
        + 5*counts["r"] + 9*counts["q"]
    )

    features.extend([
        white_material,
        black_material,
        white_material - black_material,
        white_material + black_material
    ])

    # 4. Pawn structure
    white_pawns = [
        (r, c) for r in range(8) for c in range(8)
        if board[r][c] == "P"
    ]

    black_pawns = [
        (r, c) for r in range(8) for c in range(8)
        if board[r][c] == "p"
    ]

    white_files = [sum(board[r][c] == "P" for r in range(8))
                   for c in range(8)]

    black_files = [sum(board[r][c] == "p" for r in range(8))
                   for c in range(8)]

    features.extend(white_files)
    features.extend(black_files)

    white_doubled = sum(max(0, x - 1) for x in white_files)
    black_doubled = sum(max(0, x - 1) for x in black_files)

    white_isolated = 0
    black_isolated = 0

    for c in range(8):
        if white_files[c] > 0:
            left = white_files[c-1] if c > 0 else 0
            right = white_files[c+1] if c < 7 else 0
            if left == 0 and right == 0:
                white_isolated += white_files[c]

        if black_files[c] > 0:
            left = black_files[c-1] if c > 0 else 0
            right = black_files[c+1] if c < 7 else 0
            if left == 0 and right == 0:
                black_isolated += black_files[c]

    white_passed = 0
    black_passed = 0

    for r, c in white_pawns:
        enemy_ahead = any(
            br < r and abs(bc - c) <= 1
            for br, bc in black_pawns
        )
        if not enemy_ahead:
            white_passed += 1

    for r, c in black_pawns:
        enemy_ahead = any(
            wr > r and abs(wc - c) <= 1
            for wr, wc in white_pawns
        )
        if not enemy_ahead:
            black_passed += 1

    features.extend([
        white_doubled, black_doubled,
        white_isolated, black_isolated,
        white_passed, black_passed
    ])

    # 5. King positions
    white_king = None
    black_king = None

    for r in range(8):
        for c in range(8):
            if board[r][c] == "K":
                white_king = (r, c)
            elif board[r][c] == "k":
                black_king = (r, c)

    for king in [white_king, black_king]:
        if king is None:
            features.extend([-1, -1])
        else:
            features.extend([king[0], king[1]])

    # 6. King pawn protection
    white_shield = 0
    black_shield = 0

    if white_king:
        r, c = white_king
        for rr in [r-1, r-2]:
            for cc in [c-1, c, c+1]:
                if 0 <= rr < 8 and 0 <= cc < 8:
                    white_shield += int(board[rr][cc] == "P")

    if black_king:
        r, c = black_king
        for rr in [r+1, r+2]:
            for cc in [c-1, c, c+1]:
                if 0 <= rr < 8 and 0 <= cc < 8:
                    black_shield += int(board[rr][cc] == "p")

    features.extend([white_shield, black_shield])

    # 7. Center occupancy
    white_center = 0
    black_center = 0

    for r in [2, 3, 4, 5]:
        for c in [2, 3, 4, 5]:
            if board[r][c] in "PNBRQK":
                white_center += 1
            elif board[r][c] in "pnbrqk":
                black_center += 1

    features.extend([
        white_center,
        black_center,
        white_center - black_center
    ])

    # 8. Rooks on open and semi-open files
    white_open_rooks = 0
    black_open_rooks = 0

    for r in range(8):
        for c in range(8):
            if board[r][c] == "R":
                if white_files[c] == 0 and black_files[c] == 0:
                    white_open_rooks += 1
                elif white_files[c] == 0:
                    white_open_rooks += 0.5

            elif board[r][c] == "r":
                if white_files[c] == 0 and black_files[c] == 0:
                    black_open_rooks += 1
                elif black_files[c] == 0:
                    black_open_rooks += 0.5

    features.extend([white_open_rooks, black_open_rooks])

    # 9. Bishop pair
    features.extend([
        int(counts["B"] >= 2),
        int(counts["b"] >= 2)
    ])

    # 10. Side to move
    features.append(
        1 if len(parts) > 1 and parts[1] == "w" else -1
    )

    # 11. Castling rights
    castling = parts[2] if len(parts) > 2 else "-"

    features.extend([
        int("K" in castling),
        int("Q" in castling),
        int("k" in castling),
        int("q" in castling)
    ])

    # 12. En-passant file
    ep = parts[3] if len(parts) > 3 else "-"
    ep_file = "abcdefgh".find(ep[0]) if ep != "-" else -1

    features.extend([
        int(ep_file == c) for c in range(8)
    ])

    # 13. Move counters
    halfmove = int(parts[4]) if len(parts) > 4 else 0
    fullmove = int(parts[5]) if len(parts) > 5 else 1

    features.extend([
        min(halfmove, 100),
        min(fullmove, 200)
    ])

    return np.array(features, dtype=np.float32)


# Interactive two-player chessboard
st.title("♟️ Chess Position Evaluation Using Machine Learning")
st.write(
    "White aur Black players apni turns par moves karein. "
    "Evaluate Position button current position ko trained ExtraTrees model se classify karega."
)

PIECE_SYMBOLS = {
    "P": "♙", "N": "♘", "B": "♗", "R": "♖", "Q": "♕", "K": "♔",
    "p": "♟", "n": "♞", "b": "♝", "r": "♜", "q": "♛", "k": "♚"
}

if "game_board" not in st.session_state:
    st.session_state.game_board = chess.Board()
if "selected_square" not in st.session_state:
    st.session_state.selected_square = None

board = st.session_state.game_board
selected = st.session_state.selected_square

st.subheader("Two-Player Chess")
turn_name = "White" if board.turn == chess.WHITE else "Black"
st.info(f"{turn_name} to move")

if board.is_check():
    st.warning(f"{turn_name} is in check.")
if board.is_game_over():
    st.success(f"Game over: {board.result()} — {board.outcome().termination.name.replace('_', ' ').title()}")

# Render board as clickable squares
files = list(range(8))
for rank in range(7, -1, -1):
    cols = st.columns(8, gap="small")
    for file_index in files:
        square = chess.square(file_index, rank)
        piece = board.piece_at(square)
        symbol = PIECE_SYMBOLS.get(piece.symbol(), " ") if piece else " "
        square_name = chess.square_name(square)
        is_selected = selected == square
        legal_targets = []
        if selected is not None:
            legal_targets = [m.to_square for m in board.legal_moves if m.from_square == selected]
        label = ("▶ " if is_selected else "• " if square in legal_targets else "") + symbol
        if label.strip() == "":
            label = "　"
        with cols[file_index]:
            if st.button(
                label,
                key=f"square_{square_name}",
                use_container_width=True,
                help=f"{square_name}" + (" selected" if is_selected else "")
            ):
                if selected is None:
                    if piece and piece.color == board.turn:
                        st.session_state.selected_square = square
                else:
                    move = chess.Move(selected, square)
                    # Automatically promote a pawn to a queen.
                    moving_piece = board.piece_at(selected)
                    if moving_piece and moving_piece.piece_type == chess.PAWN:
                        target_rank = chess.square_rank(square)
                        if target_rank in (0, 7):
                            move = chess.Move(selected, square, promotion=chess.QUEEN)
                    if move in board.legal_moves:
                        board.push(move)
                        st.session_state.selected_square = None
                    elif piece and piece.color == board.turn:
                        st.session_state.selected_square = square
                    else:
                        st.session_state.selected_square = None
                st.rerun()

left, right = st.columns(2)
with left:
    if st.button("Undo Last Move", use_container_width=True, disabled=(len(board.move_stack) == 0)):
        board.pop()
        st.session_state.selected_square = None
        st.rerun()
with right:
    if st.button("Reset Game", use_container_width=True):
        st.session_state.game_board = chess.Board()
        st.session_state.selected_square = None
        st.rerun()

st.caption("Select a piece, then select its destination square. Legal moves only. Pawn promotion is automatic to queen.")

with st.expander("Move History and FEN"):
    if board.move_stack:
        replay = chess.Board()
        history = []
        for move in board.move_stack:
            san = replay.san(move)
            history.append(san)
            replay.push(move)
        st.write("  ".join(f"{i + 1}. {move}" for i, move in enumerate(history)))
    else:
        st.write("No moves played yet.")
    current_fen = board.fen()
    st.code(current_fen, language="text")

st.divider()
st.subheader("Machine Learning Position Evaluation")
st.write(
    "Current board position ko evaluate karne ke liye neeche button press karein. "
    "Prediction model ki classification hai, chess engine ki guaranteed analysis nahi."
)

if st.button("Evaluate Current Position", type="primary", use_container_width=True):
    try:
        model = load_model()
        features = extract_features(board.fen())
        if len(features) != 834:
            st.error(f"Feature count error: expected 834, received {len(features)}.")
        else:
            input_data = features.reshape(1, -1)
            prediction = int(model.predict(input_data)[0])
            if prediction < 0 or prediction >= len(CLASS_NAMES):
                st.error(f"Unexpected model class: {prediction}")
            else:
                st.subheader("Prediction")
                st.success(CLASS_NAMES[prediction])

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(input_data)[0]
                    st.subheader("Class probabilities")
                    for class_index, probability in zip(model.classes_, probabilities):
                        class_index = int(class_index)
                        if 0 <= class_index < len(CLASS_NAMES):
                            st.write(f"**{CLASS_NAMES[class_index]}:** {probability * 100:.2f}%")
                            st.progress(float(probability))
    except FileNotFoundError as error:
        st.error(str(error))
    except Exception as error:
        st.error(f"Prediction could not be completed: {error}")

st.caption("Model: Tuned ExtraTrees Classifier | Input features: 834")
