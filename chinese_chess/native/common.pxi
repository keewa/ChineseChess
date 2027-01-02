
from libc.stdint cimport int8_t, int16_t, int32_t, int64_t, uint8_t, uint16_t, uint32_t, uint64_t
from libc.stddef cimport size_t
from libc.stdlib cimport calloc, free
from libc.math cimport nearbyint
from libc.string cimport memset
from cpython.ref cimport PyObject

from ..core.position import Move
from time import perf_counter as _python_perf_counter


cdef extern from *:
    """
    #include <stdint.h>
    #if defined(_MSC_VER)
    #include <intrin.h>
    static inline int cc_ctz64(uint64_t value) {
        unsigned long index = 0;
        _BitScanForward64(&index, value);
        return (int)index;
    }
    static inline int cc_msb64(uint64_t value) {
        unsigned long index = 0;
        _BitScanReverse64(&index, value);
        return (int)index;
    }
    static inline int cc_popcount64(uint64_t value) {
        return (int)__popcnt64(value);
    }
    static inline uint64_t cc_tt_load_u64(const volatile uint64_t* value) {
        return *value;
    }
    static inline uint32_t cc_tt_load_u32(const volatile uint32_t* value) {
        return *value;
    }
    static inline int32_t cc_tt_load_i32(const volatile int32_t* value) {
        return *value;
    }
    static inline uint16_t cc_tt_load_u16(const volatile uint16_t* value) {
        return *value;
    }
    static inline int16_t cc_tt_load_i16(const volatile int16_t* value) {
        return *value;
    }
    static inline uint8_t cc_tt_load_u8(const volatile uint8_t* value) {
        return *value;
    }
    static inline void cc_tt_store_u64(
        volatile uint64_t* target,
        uint64_t value
    ) {
        *target = value;
    }
    static inline void cc_tt_store_u32(
        volatile uint32_t* target,
        uint32_t value
    ) {
        *target = value;
    }
    static inline void cc_tt_store_i32(
        volatile int32_t* target,
        int32_t value
    ) {
        *target = value;
    }
    static inline void cc_tt_store_u16(
        volatile uint16_t* target,
        uint16_t value
    ) {
        *target = value;
    }
    static inline void cc_tt_store_i16(
        volatile int16_t* target,
        int16_t value
    ) {
        *target = value;
    }
    static inline void cc_tt_store_u8(
        volatile uint8_t* target,
        uint8_t value
    ) {
        *target = value;
    }
    static inline uint64_t cc_tt_load_acquire_u64(
        const volatile uint64_t* value
    ) {
        uint64_t result = *value;
        _ReadWriteBarrier();
        return result;
    }
    static inline void cc_tt_store_release_u64(
        volatile uint64_t* target,
        uint64_t value
    ) {
        _ReadWriteBarrier();
        *target = value;
        _ReadWriteBarrier();
    }
    static inline int cc_tt_claim_version(
        volatile uint64_t* target,
        uint64_t current
    ) {
        return _InterlockedCompareExchange64(
            (volatile LONG64*)target,
            (LONG64)(current + 1),
            (LONG64)current
        ) == (LONG64)current;
    }
    static inline void cc_tt_add_u64(
        volatile uint64_t* target,
        uint64_t value
    ) {
        _InterlockedExchangeAdd64((volatile LONG64*)target, value);
    }
    static inline int cc_stop_load(const volatile int32_t* value) {
        return _InterlockedCompareExchange((volatile LONG*)value, 0, 0);
    }
    static inline void cc_stop_request(volatile int32_t* value) {
        _InterlockedExchange((volatile LONG*)value, 1);
    }
    #else
    static inline int cc_ctz64(uint64_t value) {
        return __builtin_ctzll(value);
    }
    static inline int cc_msb64(uint64_t value) {
        return 63 - __builtin_clzll(value);
    }
    static inline int cc_popcount64(uint64_t value) {
        return __builtin_popcountll(value);
    }
    static inline uint64_t cc_tt_load_u64(const volatile uint64_t* value) {
        return __atomic_load_n(value, __ATOMIC_RELAXED);
    }
    static inline uint32_t cc_tt_load_u32(const volatile uint32_t* value) {
        return __atomic_load_n(value, __ATOMIC_RELAXED);
    }
    static inline int32_t cc_tt_load_i32(const volatile int32_t* value) {
        return __atomic_load_n(value, __ATOMIC_RELAXED);
    }
    static inline uint16_t cc_tt_load_u16(const volatile uint16_t* value) {
        return __atomic_load_n(value, __ATOMIC_RELAXED);
    }
    static inline int16_t cc_tt_load_i16(const volatile int16_t* value) {
        return __atomic_load_n(value, __ATOMIC_RELAXED);
    }
    static inline uint8_t cc_tt_load_u8(const volatile uint8_t* value) {
        return __atomic_load_n(value, __ATOMIC_RELAXED);
    }
    static inline void cc_tt_store_u64(
        volatile uint64_t* target,
        uint64_t value
    ) {
        __atomic_store_n(target, value, __ATOMIC_RELAXED);
    }
    static inline void cc_tt_store_u32(
        volatile uint32_t* target,
        uint32_t value
    ) {
        __atomic_store_n(target, value, __ATOMIC_RELAXED);
    }
    static inline void cc_tt_store_i32(
        volatile int32_t* target,
        int32_t value
    ) {
        __atomic_store_n(target, value, __ATOMIC_RELAXED);
    }
    static inline void cc_tt_store_u16(
        volatile uint16_t* target,
        uint16_t value
    ) {
        __atomic_store_n(target, value, __ATOMIC_RELAXED);
    }
    static inline void cc_tt_store_i16(
        volatile int16_t* target,
        int16_t value
    ) {
        __atomic_store_n(target, value, __ATOMIC_RELAXED);
    }
    static inline void cc_tt_store_u8(
        volatile uint8_t* target,
        uint8_t value
    ) {
        __atomic_store_n(target, value, __ATOMIC_RELAXED);
    }
    static inline uint64_t cc_tt_load_acquire_u64(
        const volatile uint64_t* value
    ) {
        return __atomic_load_n(value, __ATOMIC_ACQUIRE);
    }
    static inline void cc_tt_store_release_u64(
        volatile uint64_t* target,
        uint64_t value
    ) {
        __atomic_store_n(target, value, __ATOMIC_RELEASE);
    }
    static inline int cc_tt_claim_version(
        volatile uint64_t* target,
        uint64_t current
    ) {
        return __atomic_compare_exchange_n(
            target,
            &current,
            current + 1,
            0,
            __ATOMIC_ACQUIRE,
            __ATOMIC_RELAXED
        );
    }
    static inline void cc_tt_add_u64(
        volatile uint64_t* target,
        uint64_t value
    ) {
        __atomic_fetch_add(target, value, __ATOMIC_RELAXED);
    }
    static inline int cc_stop_load(const volatile int32_t* value) {
        return __atomic_load_n(value, __ATOMIC_ACQUIRE);
    }
    static inline void cc_stop_request(volatile int32_t* value) {
        __atomic_store_n(value, 1, __ATOMIC_RELEASE);
    }
    #endif
    """
    int cc_ctz64(uint64_t value) noexcept nogil
    int cc_msb64(uint64_t value) noexcept nogil
    int cc_popcount64(uint64_t value) noexcept nogil
    uint64_t cc_tt_load_u64(const volatile uint64_t* value) noexcept nogil
    uint32_t cc_tt_load_u32(const volatile uint32_t* value) noexcept nogil
    int32_t cc_tt_load_i32(const volatile int32_t* value) noexcept nogil
    uint16_t cc_tt_load_u16(const volatile uint16_t* value) noexcept nogil
    int16_t cc_tt_load_i16(const volatile int16_t* value) noexcept nogil
    uint8_t cc_tt_load_u8(const volatile uint8_t* value) noexcept nogil
    void cc_tt_store_u64(
        volatile uint64_t* target,
        uint64_t value,
    ) noexcept nogil
    void cc_tt_store_u32(
        volatile uint32_t* target,
        uint32_t value,
    ) noexcept nogil
    void cc_tt_store_i32(
        volatile int32_t* target,
        int32_t value,
    ) noexcept nogil
    void cc_tt_store_u16(
        volatile uint16_t* target,
        uint16_t value,
    ) noexcept nogil
    void cc_tt_store_i16(
        volatile int16_t* target,
        int16_t value,
    ) noexcept nogil
    void cc_tt_store_u8(
        volatile uint8_t* target,
        uint8_t value,
    ) noexcept nogil
    uint64_t cc_tt_load_acquire_u64(
        const volatile uint64_t* value,
    ) noexcept nogil
    void cc_tt_store_release_u64(
        volatile uint64_t* target,
        uint64_t value,
    ) noexcept nogil
    int cc_tt_claim_version(
        volatile uint64_t* target,
        uint64_t current,
    ) noexcept nogil
    void cc_tt_add_u64(
        volatile uint64_t* target,
        uint64_t value,
    ) noexcept nogil
    int cc_stop_load(const volatile int32_t* value) noexcept nogil
    void cc_stop_request(volatile int32_t* value) noexcept nogil


cdef extern from "Python.h":
    PyObject* PyObject_CallNoArgs(PyObject* callable) noexcept
    int PyObject_IsTrue(PyObject* value) noexcept
    double PyFloat_AsDouble(PyObject* value) noexcept
    void Py_DECREF(PyObject* value) noexcept
    void PyErr_Clear() noexcept


cdef extern from *:
    """
    #if defined(_MSC_VER)
    #define CC_NNUE_RESTRICT __restrict
    #else
    #define CC_NNUE_RESTRICT restrict
    #endif

    static void cc_nnue_initialize(
        float *CC_NNUE_RESTRICT output,
        const float *CC_NNUE_RESTRICT bias,
        int count
    ) {
        int output_index;
        for (output_index = 0; output_index < count; ++output_index) {
            output[output_index] = bias[output_index];
        }
    }

    static void cc_nnue_accumulate(
        float *CC_NNUE_RESTRICT output,
        const float *CC_NNUE_RESTRICT input,
        const float *CC_NNUE_RESTRICT weights,
        int input_count,
        int output_count
    ) {
        int index;
        int output_index;
        for (index = 0; index < input_count; ++index) {
            float input_value = input[index];
            const float *CC_NNUE_RESTRICT row =
                weights + index * output_count;
            for (output_index = 0; output_index < output_count;
                 ++output_index) {
                output[output_index] +=
                    input_value * row[output_index];
            }
        }
    }

    static void cc_nnue_add_row(
        float *CC_NNUE_RESTRICT accumulator,
        const float *CC_NNUE_RESTRICT weights,
        int count,
        float direction
    ) {
        int index;
        for (index = 0; index < count; ++index) {
            accumulator[index] += direction * weights[index];
        }
    }

    static void cc_nnue_add_two_rows(
        float *CC_NNUE_RESTRICT first_accumulator,
        const float *CC_NNUE_RESTRICT first_weights,
        float *CC_NNUE_RESTRICT second_accumulator,
        const float *CC_NNUE_RESTRICT second_weights,
        int count,
        float direction
    ) {
        int index;
        for (index = 0; index < count; ++index) {
            first_accumulator[index] += direction * first_weights[index];
            second_accumulator[index] += direction * second_weights[index];
        }
    }
    """
    void cc_nnue_initialize(
        float* output,
        const float* bias,
        int count,
    ) noexcept nogil
    void cc_nnue_accumulate(
        float* output,
        const float* input,
        const float* weights,
        int input_count,
        int output_count,
    ) noexcept nogil
    void cc_nnue_add_row(
        float* accumulator,
        const float* weights,
        int count,
        float direction,
    ) noexcept nogil
    void cc_nnue_add_two_rows(
        float* first_accumulator,
        const float* first_weights,
        float* second_accumulator,
        const float* second_weights,
        int count,
        float direction,
    ) noexcept nogil


cdef enum:
    RED = 0
    BLACK = 1
    KING = 0
    ADVISOR = 1
    ELEPHANT = 2
    HORSE = 3
    ROOK = 4
    CANNON = 5
    PAWN = 6
    PIECES_PER_SIDE = 7
    PIECE_TYPE_COUNT = 14
    SQUARE_COUNT = 90
    BOARD_WIDTH = 9
    BOARD_HEIGHT = 10
    MAX_MOVES = 160
    MAX_PLY = 256
    MAX_HISTORY = 512
    OCC_SIZE = 1024
    OCC_MASK = OCC_SIZE - 1
    DEFAULT_TT_SIZE_LOG = 18
    MIN_TT_SIZE_LOG = 12
    MAX_TT_SIZE_LOG = 23
    TT_GENERATION_MAX = 65535
    MATE_SCORE = 1_000_000
    INFINITY = 2_000_000
    STRATEGY_WIN_SCORE = 900_000
    STRATEGY_LOSS_SCORE = -900_000
    MAX_HISTORY_SCORE = 10_000
    ROOT_MOVE_BONUS = 2_000_000
    TT_MOVE_BONUS = 1_500_000
    CAPTURE_BONUS = 1_000_000
    KILLER_BONUS_0 = 900_000
    KILLER_BONUS_1 = 800_000
    MAX_QUIESCENCE_PLY = 8
    NULL_MOVE_MIN_DEPTH = 4
    NULL_MOVE_REDUCTION = 2
    MAX_EXTENSIONS_PER_LINE = 1
    LATE_MOVE_REDUCTION_MIN_DEPTH = 4
    LATE_MOVE_REDUCTION_MIN_INDEX = 4
    LATE_MOVE_REDUCTION_PLIES = 1
    MATE_DISTANCE_THRESHOLD = 999_000
    TT_EXACT = 0
    TT_LOWER = 1
    TT_UPPER = 2
    SEARCH_REPETITION_LIMIT = 3
    NATURAL_LIMIT_PLIES = 120
    RULE_CRITICAL_PLIES = 100
    OCC_EMPTY = 0
    OCC_ACTIVE = 1
    OCC_DELETED = 2
    NO_MOVE = -1
    NO_SQUARE = -1
    NNUE_SCORE_LIMIT = 30_000
    COMPACT_FEATURE_VERSION = 4
    COMPACT_FEATURE_COUNT = 692
    RELATION_AGGREGATE_FEATURES = 12
    RELATION_TARGET_FEATURES = 48
    RELATION_WITH_TARGET_FEATURES = 60
    RELATION_ROLE_COUNT = 4
    RELATION_TARGET_COUNT = 4
    RELATION_COUNT_LEVELS = 3
    RELATION_MAX_COUNT_WIDTH = 16
    MAX_RELATION_SOURCES = 80


cdef uint64_t KING_TARGETS[2][SQUARE_COUNT][2]
cdef uint64_t ADVISOR_TARGETS[2][SQUARE_COUNT][2]
cdef uint64_t PAWN_TARGETS[2][SQUARE_COUNT][2]
cdef uint64_t KING_ATTACKERS[2][SQUARE_COUNT][2]
cdef uint64_t ADVISOR_ATTACKERS[2][SQUARE_COUNT][2]
cdef uint64_t PAWN_ATTACKERS[2][SQUARE_COUNT][2]
cdef uint8_t ELEPHANT_COUNT[2][SQUARE_COUNT]
cdef uint8_t ELEPHANT_TARGET[2][SQUARE_COUNT][4]
cdef uint8_t ELEPHANT_BLOCKER[2][SQUARE_COUNT][4]
cdef uint8_t HORSE_COUNT[2][SQUARE_COUNT]
cdef uint8_t HORSE_TARGET[2][SQUARE_COUNT][8]
cdef uint8_t HORSE_BLOCKER[2][SQUARE_COUNT][8]
cdef uint8_t HORSE_LEG[2][SQUARE_COUNT][4]
cdef uint8_t ELEPHANT_ATTACKER_COUNT[2][SQUARE_COUNT]
cdef uint8_t ELEPHANT_ATTACKER_SOURCE[2][SQUARE_COUNT][4]
cdef uint8_t ELEPHANT_ATTACKER_BLOCKER[2][SQUARE_COUNT][4]
cdef uint64_t ELEPHANT_ATTACKER_MASK[2][SQUARE_COUNT][2]
cdef uint8_t HORSE_ATTACKER_COUNT[2][SQUARE_COUNT]
cdef uint8_t HORSE_ATTACKER_SOURCE[2][SQUARE_COUNT][8]
cdef uint8_t HORSE_ATTACKER_BLOCKER[2][SQUARE_COUNT][8]
cdef uint64_t HORSE_ATTACKER_MASK[2][SQUARE_COUNT][2]
cdef uint8_t RAY_COUNT[SQUARE_COUNT][4]
cdef uint8_t RAY_SQUARE[SQUARE_COUNT][4][9]
cdef uint64_t RAY_MASK[SQUARE_COUNT][4][2]
cdef uint64_t RAY_PREFIX_MASK[SQUARE_COUNT][4][BOARD_HEIGHT + 1][2]
cdef uint8_t RAY_SQUARE_INDEX[SQUARE_COUNT][4][SQUARE_COUNT]
cdef uint64_t HORSE_RELATION_SOURCES[SQUARE_COUNT][2]
cdef uint8_t HORSE_LEG_COUNT[SQUARE_COUNT]
cdef uint8_t HORSE_LEG_SQUARE[SQUARE_COUNT][4]
cdef uint64_t HORSE_LEG_ATTACKS[SQUARE_COUNT][4][2]
cdef int32_t PIECE_SQUARE[SQUARE_COUNT][PIECE_TYPE_COUNT]
cdef int32_t PIECE_VALUE[PIECES_PER_SIDE]
cdef int32_t MAJOR_PHASE_VALUE[PIECES_PER_SIDE]
cdef int32_t PAWN_PHASE_DELTA[SQUARE_COUNT][PIECE_TYPE_COUNT]
cdef int32_t PAWN_GROUP_BONUS[6]
cdef int32_t ADVISOR_PAIR_BONUS = 0
cdef int32_t ELEPHANT_PAIR_BONUS = 0
cdef int32_t FULL_DEFENSE_BONUS = 0
cdef int32_t PHASE_FULL_MAJOR_SCORE = 0
cdef int32_t PHASE_MAX_WEIGHT = 0
cdef int32_t PALACE_BLOCKER_PENALTY = 0
cdef uint64_t ZOBRIST_PIECE[PIECE_TYPE_COUNT][SQUARE_COUNT]
cdef int16_t NNUE_COMPACT_INDEX[PIECE_TYPE_COUNT][SQUARE_COUNT]
cdef uint64_t ZOBRIST_SIDE = 0


ctypedef struct NNUEState:
    int feature_version
    int relation_features
    int feature_width
    int input_width
    int hidden1_width
    int hidden2_width
    const float* feature_weights
    const float* hidden1_weights
    const float* hidden1_bias
    const float* hidden2_weights
    const float* hidden2_bias
    const float* output_weights
    const float* output_bias
    float* accumulators
    float* hidden1
    float* hidden2
    int32_t* relation_counts
    int32_t* relation_before_counts
    int* relation_pieces
    int* relation_before_squares
    int* relation_after_squares
    float* relation_projection
    uint8_t mirrored[2]
    uint64_t flips
    uint64_t refreshes


ctypedef struct Board:
    uint64_t pieces[PIECE_TYPE_COUNT][2]
    uint64_t color_mask[2][2]
    uint64_t hash
    int8_t square_piece[SQUARE_COUNT]
    int32_t halfmove_clock
    int32_t fullmove_number
    int8_t side
    NNUEState* nnue
    int32_t eval_linear
    int32_t phase_pieces
    int32_t cannon_balance
    int32_t major_score
    int32_t pawn_delta
    int32_t pawn_count[2]
    int32_t advisor_count[2]
    int32_t elephant_count[2]


ctypedef struct Undo:
    int32_t move
    int8_t captured
    int8_t side
    int32_t halfmove_clock
    int32_t fullmove_number
    uint64_t hash
    uint8_t nnue_flip
    int32_t relation_delta[RELATION_MAX_COUNT_WIDTH]


ctypedef struct RuleState:
    uint64_t root_hash
    int8_t root_side
    uint64_t root_pieces[PIECE_TYPE_COUNT][2]
    int32_t entry_count
    int32_t active_start
    int32_t capture_age
    int32_t capture_age_before[MAX_HISTORY]
    int32_t restore_active_start[MAX_HISTORY]
    int32_t entry_move[MAX_HISTORY]
    int8_t entry_mover[MAX_HISTORY]
    int8_t entry_gave_check[MAX_HISTORY]
    uint64_t entry_hash[MAX_HISTORY]
    int8_t entry_side[MAX_HISTORY]
    uint64_t entry_pieces[MAX_HISTORY * PIECE_TYPE_COUNT * 2]
    uint8_t occ_state[OCC_SIZE]
    uint64_t occ_hash[OCC_SIZE]
    int8_t occ_side[OCC_SIZE]
    uint64_t occ_pieces[OCC_SIZE * PIECE_TYPE_COUNT * 2]
    int32_t occ_count[OCC_SIZE]
    int32_t occ_deleted


ctypedef struct TTEntry:
    uint64_t key
    int32_t score
    int32_t depth
    int32_t extensions_left
    int32_t recapture_square
    uint32_t best_move
    int32_t bound
    uint8_t rule_dependent


ctypedef struct TTRecord:
    uint64_t version
    uint64_t key
    uint32_t move
    int32_t score
    uint16_t age
    int16_t depth
    uint8_t meta
    uint8_t recapture


ctypedef struct StrategyCardEntry:
    uint64_t key
    uint8_t source
    uint8_t target
    int8_t result


ctypedef struct Search:
    Board board
    RuleState rule
    NNUEState nnue
    int64_t nodes
    int64_t node_limit
    double deadline
    PyObject* stop_callback
    PyObject* perf_counter_func
    bint has_deadline
    bint natural_limit_enabled
    bint strict_check_repetitions
    int32_t callback_error
    int32_t stopped
    int32_t overflow
    int32_t history_scores[PIECE_TYPE_COUNT * SQUARE_COUNT]
    int32_t killers[MAX_PLY][2]
    uint64_t cycle_path[MAX_PLY]
    int32_t pv[MAX_PLY][MAX_PLY]
    int16_t pv_len[MAX_PLY]
    TTRecord* tt_entries
    uint64_t* tt_counters
    StrategyCardEntry* strategy_cards
    size_t strategy_card_count
    int32_t strategy_card_max_pieces
    int32_t strategy_card_max_major
    bint strategy_cards_enabled
    uint32_t tt_mask
    uint16_t tt_generation
    bint tt_concurrent
    int64_t tt_write_attempts
    int64_t tt_write_skips
    int64_t tt_read_races
    volatile int32_t* stop_signal
    bint last_tainted
    bint path_repeated
    bint rule_involved


cdef class NativeStrategyCards:
    cdef StrategyCardEntry* entries
    cdef size_t entry_count
    cdef int32_t piece_limit
    cdef int32_t major_limit

    def __cinit__(self):
        self.entries = NULL
        self.entry_count = 0
        self.piece_limit = 0
        self.major_limit = 0

    def __init__(self, entries, int max_pieces=0, int max_major=0):
        cdef size_t index
        cdef uint64_t previous = 0
        cdef StrategyCardEntry* entry
        if max_pieces < 0:
            raise ValueError("strategy card piece limit cannot be negative")
        if max_major < 0:
            raise ValueError("strategy card major limit cannot be negative")
        self.piece_limit = max_pieces
        self.major_limit = max_major
        self.entry_count = len(entries)
        if self.entry_count == 0:
            return
        self.entries = <StrategyCardEntry*>calloc(
            self.entry_count,
            sizeof(StrategyCardEntry),
        )
        if self.entries == NULL:
            self.entry_count = 0
            raise MemoryError()
        for index, item in enumerate(entries):
            key, source, target, result = item
            key = int(key)
            source = int(source)
            target = int(target)
            result = int(result)
            if index and key <= previous:
                raise ValueError("strategy card keys must be strictly increasing")
            if not (0 <= source < SQUARE_COUNT and 0 <= target < SQUARE_COUNT):
                raise ValueError("strategy card square is out of range")
            if result not in (-1, 0, 1):
                raise ValueError("strategy card result is invalid")
            previous = key
            entry = &self.entries[index]
            entry.key = <uint64_t>key
            entry.source = <uint8_t>source
            entry.target = <uint8_t>target
            entry.result = <int8_t>result

    def __dealloc__(self):
        free(self.entries)

    @property
    def count(self):
        return int(self.entry_count)

    @property
    def max_pieces(self):
        return int(self.piece_limit)

    @property
    def max_major(self):
        return int(self.major_limit)



cdef inline int32_t encode_move(int piece, int from_square, int to_square) noexcept nogil:
    return (piece << 14) | (from_square << 7) | to_square


cdef inline int move_piece(int32_t move) noexcept nogil:
    return move >> 14


cdef inline int move_from(int32_t move) noexcept nogil:
    return (move >> 7) & 127


cdef inline int move_to(int32_t move) noexcept nogil:
    return move & 127


cdef inline int move_index(int32_t move) noexcept nogil:
    if move < 0:
        return -1
    return move


def _initialize_tables():
    global ZOBRIST_SIDE
    global PHASE_FULL_MAJOR_SCORE
    global PHASE_MAX_WEIGHT
    global PALACE_BLOCKER_PENALTY
    global ADVISOR_PAIR_BONUS
    global ELEPHANT_PAIR_BONUS
    global FULL_DEFENSE_BONUS
    cdef int color
    cdef int source
    cdef int target
    cdef int index
    cdef int entry
    cdef int direction
    cdef int ray_index
    cdef int piece
    cdef int square_index
    cdef int blocker_square
    cdef bint found
    cdef object item
    cdef object mask_value
    cdef uint64_t prefix_low
    cdef uint64_t prefix_high

    from ..core import evaluation as evaluation_module
    from ..core import layout as layout_module
    from ..core import position as position_module
    from ..nnue import features as nnue_features_module

    for color in range(2):
        for source in range(SQUARE_COUNT):
            mask_value = layout_module.KING_TARGETS[color][source]
            KING_TARGETS[color][source][0] = <uint64_t>(mask_value & 0xFFFFFFFFFFFFFFFF)
            KING_TARGETS[color][source][1] = <uint64_t>(mask_value >> 64)
            mask_value = layout_module.ADVISOR_TARGETS[color][source]
            ADVISOR_TARGETS[color][source][0] = <uint64_t>(mask_value & 0xFFFFFFFFFFFFFFFF)
            ADVISOR_TARGETS[color][source][1] = <uint64_t>(mask_value >> 64)
            mask_value = layout_module.PAWN_TARGETS[color][source]
            PAWN_TARGETS[color][source][0] = <uint64_t>(mask_value & 0xFFFFFFFFFFFFFFFF)
            PAWN_TARGETS[color][source][1] = <uint64_t>(mask_value >> 64)
            mask_value = layout_module.KING_ATTACKERS[color][source]
            KING_ATTACKERS[color][source][0] = <uint64_t>(mask_value & 0xFFFFFFFFFFFFFFFF)
            KING_ATTACKERS[color][source][1] = <uint64_t>(mask_value >> 64)
            mask_value = layout_module.ADVISOR_ATTACKERS[color][source]
            ADVISOR_ATTACKERS[color][source][0] = <uint64_t>(mask_value & 0xFFFFFFFFFFFFFFFF)
            ADVISOR_ATTACKERS[color][source][1] = <uint64_t>(mask_value >> 64)
            mask_value = layout_module.PAWN_ATTACKERS[color][source]
            PAWN_ATTACKERS[color][source][0] = <uint64_t>(mask_value & 0xFFFFFFFFFFFFFFFF)
            PAWN_ATTACKERS[color][source][1] = <uint64_t>(mask_value >> 64)

            entries = layout_module.ELEPHANT_TARGETS[color][source]
            ELEPHANT_COUNT[color][source] = len(entries)
            for entry in range(len(entries)):
                item = entries[entry]
                ELEPHANT_TARGET[color][source][entry] = item.target
                ELEPHANT_BLOCKER[color][source][entry] = item.blocker

            entries = layout_module.HORSE_TARGETS[color][source]
            HORSE_COUNT[color][source] = len(entries)
            for direction in range(4):
                HORSE_LEG[color][source][direction] = 255
            for entry in range(len(entries)):
                item = entries[entry]
                HORSE_TARGET[color][source][entry] = item.target
                HORSE_BLOCKER[color][source][entry] = item.blocker
                HORSE_RELATION_SOURCES[item.target][source >> 6] |= (
                    <uint64_t>1 << (source & 63)
                )
                HORSE_RELATION_SOURCES[item.blocker][source >> 6] |= (
                    <uint64_t>1 << (source & 63)
                )
                blocker_square = int(item.blocker)
                found = False
                for direction in range(4):
                    if HORSE_LEG[color][source][direction] == blocker_square:
                        found = True
                        break
                if not found:
                    for direction in range(4):
                        if HORSE_LEG[color][source][direction] == 255:
                            HORSE_LEG[color][source][direction] = blocker_square
                            break

            entries = layout_module.ELEPHANT_ATTACKERS[color][source]
            ELEPHANT_ATTACKER_COUNT[color][source] = len(entries)
            for entry in range(len(entries)):
                item = entries[entry]
                ELEPHANT_ATTACKER_SOURCE[color][source][entry] = item.target
                ELEPHANT_ATTACKER_BLOCKER[color][source][entry] = item.blocker
                ELEPHANT_ATTACKER_MASK[color][source][
                    item.target >> 6
                ] |= <uint64_t>1 << (item.target & 63)

            entries = layout_module.HORSE_ATTACKERS[color][source]
            HORSE_ATTACKER_COUNT[color][source] = len(entries)
            for entry in range(len(entries)):
                item = entries[entry]
                HORSE_ATTACKER_SOURCE[color][source][entry] = item.target
                HORSE_ATTACKER_BLOCKER[color][source][entry] = item.blocker
                HORSE_ATTACKER_MASK[color][source][
                    item.target >> 6
                ] |= <uint64_t>1 << (item.target & 63)

    for source in range(SQUARE_COUNT):
        rays = layout_module.RAYS[source]
        for direction in range(4):
            RAY_MASK[source][direction][0] = 0
            RAY_MASK[source][direction][1] = 0
            RAY_PREFIX_MASK[source][direction][0][0] = 0
            RAY_PREFIX_MASK[source][direction][0][1] = 0
            prefix_low = 0
            prefix_high = 0
            ray = rays[direction]
            RAY_COUNT[source][direction] = len(ray)
            for ray_index in range(len(ray)):
                square_index = int(ray[ray_index])
                RAY_SQUARE[source][direction][ray_index] = square_index
                RAY_SQUARE_INDEX[source][direction][
                    square_index
                ] = ray_index + 1
                RAY_MASK[source][direction][square_index >> 6] |= (
                    <uint64_t>1 << (square_index & 63)
                )
                if square_index < 64:
                    prefix_low |= <uint64_t>1 << square_index
                else:
                    prefix_high |= <uint64_t>1 << (square_index - 64)
                RAY_PREFIX_MASK[source][direction][ray_index + 1][0] = prefix_low
                RAY_PREFIX_MASK[source][direction][ray_index + 1][1] = prefix_high

        HORSE_LEG_COUNT[source] = 0
        for direction in range(4):
            HORSE_LEG_ATTACKS[source][direction][0] = 0
            HORSE_LEG_ATTACKS[source][direction][1] = 0
            if HORSE_LEG[0][source][direction] != 255:
                HORSE_LEG_SQUARE[source][
                    HORSE_LEG_COUNT[source]
                ] = HORSE_LEG[0][source][direction]
                HORSE_LEG_COUNT[source] += 1
        for entry in range(HORSE_COUNT[0][source]):
            blocker_square = HORSE_BLOCKER[0][source][entry]
            target_square = HORSE_TARGET[0][source][entry]
            for direction in range(4):
                if (
                    direction < HORSE_LEG_COUNT[source]
                    and HORSE_LEG_SQUARE[source][direction]
                    == blocker_square
                ):
                    HORSE_LEG_ATTACKS[source][direction][
                        target_square >> 6
                    ] |= (
                        <uint64_t>1
                        << (target_square & 63)
                    )
                    break

    for piece in range(PIECE_TYPE_COUNT):
        for square_index in range(SQUARE_COUNT):
            PIECE_SQUARE[square_index][piece] = evaluation_module.PIECE_SQUARE_VALUES[piece][square_index]
            PAWN_PHASE_DELTA[square_index][piece] = evaluation_module.PAWN_PHASE_DELTA_VALUES[piece][square_index]
            ZOBRIST_PIECE[piece][square_index] = <uint64_t>(
                position_module.ZOBRIST_PIECE_KEYS[piece][square_index]
                & 0xFFFFFFFFFFFFFFFF
            )
            NNUE_COMPACT_INDEX[piece][square_index] = <int16_t>(
                nnue_features_module.COMPACT_FEATURE_INDEX[piece][square_index]
            )

    for piece in range(PIECES_PER_SIDE):
        PIECE_VALUE[piece] = evaluation_module.PIECE_VALUES[piece]
        MAJOR_PHASE_VALUE[piece] = evaluation_module.MAJOR_PHASE_VALUES[piece]
    for index in range(6):
        PAWN_GROUP_BONUS[index] = evaluation_module.PAWN_GROUP_BONUS[index]
    ADVISOR_PAIR_BONUS = evaluation_module.ADVISOR_PAIR_BONUS
    ELEPHANT_PAIR_BONUS = evaluation_module.ELEPHANT_PAIR_BONUS
    FULL_DEFENSE_BONUS = evaluation_module.FULL_DEFENSE_BONUS
    PHASE_FULL_MAJOR_SCORE = evaluation_module.PHASE_FULL_MAJOR_SCORE
    PHASE_MAX_WEIGHT = evaluation_module.PHASE_MAX_WEIGHT
    PALACE_BLOCKER_PENALTY = evaluation_module.PALACE_BLOCKER_PENALTY
    ZOBRIST_SIDE = <uint64_t>(
        position_module.ZOBRIST_SIDE_KEY & 0xFFFFFFFFFFFFFFFF
    )


