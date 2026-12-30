# cython: language_level=3

from libc.stdint cimport int8_t, int16_t, int32_t, int64_t, uint8_t, uint16_t, uint32_t, uint64_t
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
    static inline int64_t cc_bound_load(volatile int64_t* value) {
        return (int64_t)_InterlockedCompareExchange64(
            (volatile LONG64*)value, 0, 0
        );
    }
    static inline int cc_bound_raise(
        volatile int64_t* value,
        int64_t candidate
    ) {
        LONG64 current = _InterlockedCompareExchange64(
            (volatile LONG64*)value, 0, 0
        );
        while (candidate > current) {
            LONG64 previous = _InterlockedCompareExchange64(
                (volatile LONG64*)value, candidate, current
            );
            if (previous == current) {
                return 1;
            }
            current = previous;
        }
        return 0;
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
    static inline int64_t cc_bound_load(volatile int64_t* value) {
        return __atomic_load_n(value, __ATOMIC_RELAXED);
    }
    static inline int cc_bound_raise(
        volatile int64_t* value,
        int64_t candidate
    ) {
        int64_t current = __atomic_load_n(value, __ATOMIC_RELAXED);
        while (candidate > current) {
            if (__atomic_compare_exchange_n(
                value,
                &current,
                candidate,
                0,
                __ATOMIC_RELAXED,
                __ATOMIC_RELAXED
            )) {
                return 1;
            }
        }
        return 0;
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
    #endif
    """
    int cc_ctz64(uint64_t value) noexcept nogil
    int cc_msb64(uint64_t value) noexcept nogil
    int cc_popcount64(uint64_t value) noexcept nogil
    int64_t cc_bound_load(volatile int64_t* value) noexcept nogil
    int cc_bound_raise(
        volatile int64_t* value,
        int64_t candidate,
    ) noexcept nogil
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
    MAX_PEER_TABLES = 31
    MAX_HISTORY = 512
    OCC_SIZE = 1024
    OCC_MASK = OCC_SIZE - 1
    DEFAULT_TT_SIZE_LOG = 18
    MIN_TT_SIZE_LOG = 12
    MAX_TT_SIZE_LOG = 23
    TT_GENERATION_MAX = 65535
    MATE_SCORE = 1_000_000
    INFINITY = 2_000_000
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


ctypedef struct TTRecord:
    uint64_t version
    uint64_t key
    uint32_t move
    int32_t score
    uint16_t age
    int16_t depth
    uint8_t meta
    uint8_t recapture


ctypedef struct TTPrivateRecord:
    uint64_t key
    uint32_t move
    int32_t score
    uint16_t age
    int16_t depth
    uint8_t meta
    uint8_t recapture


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
    int32_t callback_error
    int32_t stopped
    int32_t overflow
    int32_t history_scores[PIECE_TYPE_COUNT * SQUARE_COUNT]
    int32_t killers[MAX_PLY][2]
    uint64_t cycle_path[MAX_PLY]
    int32_t pv[MAX_PLY][MAX_PLY]
    int16_t pv_len[MAX_PLY]
    TTRecord* tt_entries
    TTPrivateRecord* tt_private_entries
    uint32_t tt_mask
    uint16_t tt_generation
    bint tt_versioned
    bint has_peer_table
    int peer_table_count
    TTRecord* peer_tt_entries[MAX_PEER_TABLES]
    uint32_t peer_tt_masks[MAX_PEER_TABLES]
    int64_t peer_tt_probes
    int64_t peer_tt_key_matches
    int64_t peer_tt_valid
    int64_t peer_tt_moves
    int64_t peer_tt_cutoffs
    int64_t peer_tt_races
    int64_t peer_fallback_valid
    int64_t peer_fallback_cutoffs
    int32_t root_moves[MAX_MOVES]
    int root_move_count
    int64_t* root_bound
    int root_bound_depth
    bint root_improved


cdef class NativeRootBound:
    cdef int64_t value

    def __cinit__(self, int64_t initial=-2000000):
        self.value = initial

    @property
    def score(self):
        return int(cc_bound_load(&self.value))


cdef class NativeTranspositionTable:
    cdef TTRecord* entries
    cdef TTPrivateRecord* private_entries
    cdef bint shared
    cdef uint32_t entry_count
    cdef uint16_t current_generation
    cdef int configured_size_log

    def __cinit__(
        self,
        int size_log=DEFAULT_TT_SIZE_LOG,
        bint shared=False,
    ):
        if size_log < MIN_TT_SIZE_LOG or size_log > MAX_TT_SIZE_LOG:
            raise ValueError(
                "transposition table size log must be between {} and {}".format(
                    MIN_TT_SIZE_LOG,
                    MAX_TT_SIZE_LOG,
                )
            )
        self.entries = NULL
        self.private_entries = NULL
        self.shared = shared
        self.configured_size_log = size_log
        self.entry_count = <uint32_t>1 << size_log
        self.current_generation = 0
        if shared:
            self.entries = <TTRecord*>calloc(
                self.entry_count,
                sizeof(TTRecord),
            )
        else:
            self.private_entries = <TTPrivateRecord*>calloc(
                self.entry_count,
                sizeof(TTPrivateRecord),
            )
        if (shared and self.entries == NULL) or (
            not shared and self.private_entries == NULL
        ):
            free(self.entries)
            free(self.private_entries)
            self.entries = NULL
            self.private_entries = NULL
            raise MemoryError()

    def __dealloc__(self):
        free(self.entries)
        free(self.private_entries)

    @property
    def size_log(self):
        return self.configured_size_log

    @property
    def size(self):
        return self.entry_count

    @property
    def generation(self):
        return self.current_generation

    def clear(self):
        if self.entries != NULL:
            memset(self.entries, 0, self.entry_count * sizeof(TTRecord))
        else:
            memset(
                self.private_entries,
                0,
                self.entry_count * sizeof(TTPrivateRecord),
            )
        self.current_generation = 0

    cdef void advance_generation(self) noexcept:
        if self.current_generation >= TT_GENERATION_MAX:
            if self.entries != NULL:
                memset(self.entries, 0, self.entry_count * sizeof(TTRecord))
            else:
                memset(
                    self.private_entries,
                    0,
                    self.entry_count * sizeof(TTPrivateRecord),
                )
            self.current_generation = 1
        else:
            self.current_generation += 1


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
            ZOBRIST_PIECE[piece][square_index] = <uint64_t>(
                position_module.ZOBRIST_PIECE_KEYS[piece][square_index]
                & 0xFFFFFFFFFFFFFFFF
            )
            NNUE_COMPACT_INDEX[piece][square_index] = <int16_t>(
                nnue_features_module.COMPACT_FEATURE_INDEX[piece][square_index]
            )

    for piece in range(PIECES_PER_SIDE):
        PIECE_VALUE[piece] = evaluation_module.PIECE_VALUES[piece]
    ZOBRIST_SIDE = <uint64_t>(
        position_module.ZOBRIST_SIDE_KEY & 0xFFFFFFFFFFFFFFFF
    )


cdef inline void clear_pv(Search* search, int ply) noexcept nogil:
    search.pv_len[ply] = 0


cdef inline void update_pv(Search* search, int ply, int32_t move) noexcept nogil:
    cdef int child_len = search.pv_len[ply + 1]
    cdef int index
    search.pv[ply][0] = move
    for index in range(child_len):
        search.pv[ply][index + 1] = search.pv[ply + 1][index]
    search.pv_len[ply] = child_len + 1


cdef inline bint board_piece_key_equal(
    Board* board,
    uint64_t key_hash,
    int key_side,
    uint64_t* key_pieces,
) noexcept nogil:
    cdef int index
    if board.hash != key_hash or board.side != key_side:
        return False
    for index in range(PIECE_TYPE_COUNT):
        if (
            board.pieces[index][0] != key_pieces[index * 2]
            or board.pieces[index][1] != key_pieces[index * 2 + 1]
        ):
            return False
    return True


cdef inline bint entry_key_equals(
    RuleState* rule,
    int entry,
    uint64_t key_hash,
    int key_side,
    uint64_t* key_pieces,
) noexcept nogil:
    cdef int index
    cdef int offset = entry * PIECE_TYPE_COUNT * 2
    if rule.entry_hash[entry] != key_hash or rule.entry_side[entry] != key_side:
        return False
    for index in range(PIECE_TYPE_COUNT):
        if (
            rule.entry_pieces[offset + index * 2] != key_pieces[index * 2]
            or rule.entry_pieces[offset + index * 2 + 1] != key_pieces[index * 2 + 1]
        ):
            return False
    return True


cdef inline bint root_key_equals(
    RuleState* rule,
    uint64_t key_hash,
    int key_side,
    uint64_t* key_pieces,
) noexcept nogil:
    cdef int index
    if rule.root_hash != key_hash or rule.root_side != key_side:
        return False
    for index in range(PIECE_TYPE_COUNT):
        if (
            rule.root_pieces[index][0] != key_pieces[index * 2]
            or rule.root_pieces[index][1] != key_pieces[index * 2 + 1]
        ):
            return False
    return True


cdef inline bint entry_key_matches_board(RuleState* rule, int entry, Board* board) noexcept nogil:
    cdef int index
    cdef int offset = entry * PIECE_TYPE_COUNT * 2
    if rule.entry_hash[entry] != board.hash or rule.entry_side[entry] != board.side:
        return False
    for index in range(PIECE_TYPE_COUNT):
        if (
            rule.entry_pieces[offset + index * 2] != board.pieces[index][0]
            or rule.entry_pieces[offset + index * 2 + 1] != board.pieces[index][1]
        ):
            return False
    return True


cdef void occ_clear(Search* search) noexcept nogil:
    cdef int index
    for index in range(OCC_SIZE):
        search.rule.occ_state[index] = OCC_EMPTY
        search.rule.occ_count[index] = 0
    search.rule.occ_deleted = 0


cdef void occ_insert_key(
    Search* search,
    uint64_t key_hash,
    int key_side,
    uint64_t* key_pieces,
) noexcept nogil:
    cdef int slot = <int>(key_hash & OCC_MASK)
    cdef int first_deleted = -1
    cdef int probe
    cdef int index
    cdef int offset
    cdef int same
    for probe in range(OCC_SIZE):
        if search.rule.occ_state[slot] == OCC_EMPTY:
            break
        if search.rule.occ_state[slot] == OCC_DELETED:
            if first_deleted < 0:
                first_deleted = slot
        elif (
            search.rule.occ_hash[slot] == key_hash
            and search.rule.occ_side[slot] == key_side
        ):
            offset = slot * PIECE_TYPE_COUNT * 2
            same = 1
            for index in range(PIECE_TYPE_COUNT * 2):
                if search.rule.occ_pieces[offset + index] != key_pieces[index]:
                    same = 0
                    break
            if same:
                search.rule.occ_count[slot] += 1
                return
        slot = (slot + 1) & OCC_MASK

    if first_deleted >= 0:
        slot = first_deleted
        search.rule.occ_deleted -= 1
    search.rule.occ_state[slot] = OCC_ACTIVE
    search.rule.occ_hash[slot] = key_hash
    search.rule.occ_side[slot] = key_side
    search.rule.occ_count[slot] = 1
    offset = slot * PIECE_TYPE_COUNT * 2
    for index in range(PIECE_TYPE_COUNT * 2):
        search.rule.occ_pieces[offset + index] = key_pieces[index]


cdef int occ_find_key(
    Search* search,
    uint64_t key_hash,
    int key_side,
    uint64_t* key_pieces,
) noexcept nogil:
    cdef int slot = <int>(key_hash & OCC_MASK)
    cdef int probe
    cdef int index
    cdef int offset
    for probe in range(OCC_SIZE):
        if search.rule.occ_state[slot] == OCC_EMPTY:
            return -1
        if (
            search.rule.occ_state[slot] == OCC_ACTIVE
            and search.rule.occ_hash[slot] == key_hash
            and search.rule.occ_side[slot] == key_side
        ):
            offset = slot * PIECE_TYPE_COUNT * 2
            index = 0
            while index < PIECE_TYPE_COUNT * 2 and search.rule.occ_pieces[offset + index] == key_pieces[index]:
                index += 1
            if index == PIECE_TYPE_COUNT * 2:
                return slot
        slot = (slot + 1) & OCC_MASK
    return -1


cdef void occ_rebuild(Search* search) noexcept nogil:
    cdef int entry
    cdef int first_entry = search.rule.active_start
    occ_clear(search)
    if search.rule.active_start == 0:
        occ_insert_key(
            search,
            search.rule.root_hash,
            search.rule.root_side,
            &search.rule.root_pieces[0][0],
        )
    if first_entry < 0:
        first_entry = 0
    for entry in range(first_entry, search.rule.entry_count):
        occ_insert_key(
            search,
            search.rule.entry_hash[entry],
            search.rule.entry_side[entry],
            &search.rule.entry_pieces[entry * PIECE_TYPE_COUNT * 2],
        )


cdef int occurrence_count_current(Search* search) noexcept nogil:
    cdef int slot = occ_find_key(
        search,
        search.board.hash,
        search.board.side,
        &search.board.pieces[0][0],
    )
    if slot < 0:
        return 0
    return search.rule.occ_count[slot]


cdef void history_record_move(
    Search* search,
    int32_t move,
    int mover,
    int captured,
    int gave_check,
) noexcept nogil:
    cdef int entry = search.rule.entry_count
    cdef int index
    cdef int offset
    if entry >= MAX_HISTORY:
        search.overflow = 1
        return
    offset = entry * PIECE_TYPE_COUNT * 2
    search.rule.capture_age_before[entry] = search.rule.capture_age
    search.rule.restore_active_start[entry] = -1
    search.rule.entry_move[entry] = move
    search.rule.entry_mover[entry] = mover
    search.rule.entry_gave_check[entry] = gave_check
    search.rule.entry_hash[entry] = search.board.hash
    search.rule.entry_side[entry] = search.board.side
    for index in range(PIECE_TYPE_COUNT):
        search.rule.entry_pieces[offset + index * 2] = search.board.pieces[index][0]
        search.rule.entry_pieces[offset + index * 2 + 1] = search.board.pieces[index][1]
    search.rule.entry_count += 1
    if captured >= 0:
        search.rule.capture_age = 0
    else:
        search.rule.capture_age += 1
    occ_insert_key(
        search,
        search.board.hash,
        search.board.side,
        &search.board.pieces[0][0],
    )


cdef void history_record_null(Search* search, int mover) noexcept nogil:
    cdef int entry = search.rule.entry_count
    cdef int index
    cdef int offset
    if entry >= MAX_HISTORY:
        search.overflow = 1
        return
    offset = entry * PIECE_TYPE_COUNT * 2
    search.rule.capture_age_before[entry] = search.rule.capture_age
    search.rule.restore_active_start[entry] = search.rule.active_start
    search.rule.entry_move[entry] = NO_MOVE
    search.rule.entry_mover[entry] = mover
    search.rule.entry_gave_check[entry] = 0
    search.rule.entry_hash[entry] = search.board.hash
    search.rule.entry_side[entry] = search.board.side
    for index in range(PIECE_TYPE_COUNT):
        search.rule.entry_pieces[offset + index * 2] = search.board.pieces[index][0]
        search.rule.entry_pieces[offset + index * 2 + 1] = search.board.pieces[index][1]
    search.rule.active_start = entry + 1
    search.rule.entry_count += 1
    occ_rebuild(search)


cdef void history_pop(Search* search) noexcept nogil:
    cdef int entry = search.rule.entry_count - 1
    cdef int slot
    cdef int offset = entry * PIECE_TYPE_COUNT * 2
    if entry < 0:
        search.overflow = 1
        return
    if search.rule.entry_move[entry] == NO_MOVE:
        search.rule.entry_count -= 1
        search.rule.active_start = search.rule.restore_active_start[entry]
        search.rule.capture_age = search.rule.capture_age_before[entry]
        occ_rebuild(search)
        return
    slot = occ_find_key(
        search,
        search.rule.entry_hash[entry],
        search.rule.entry_side[entry],
        &search.rule.entry_pieces[offset],
    )
    search.rule.entry_count -= 1
    search.rule.capture_age = search.rule.capture_age_before[entry]
    if slot >= 0:
        if search.rule.occ_count[slot] > 1:
            search.rule.occ_count[slot] -= 1
        else:
            search.rule.occ_state[slot] = OCC_DELETED
            search.rule.occ_count[slot] = 0
            search.rule.occ_deleted += 1
    if search.rule.occ_deleted > 256:
        occ_rebuild(search)


cdef inline bint rule_critical(Search* search) noexcept nogil:
    return (
        search.natural_limit_enabled
        and search.rule.capture_age >= RULE_CRITICAL_PLIES
    )


cdef void load_rule_position(
    RuleState* rule,
    int ply,
    Board* board,
) noexcept nogil:
    cdef int piece
    cdef int square_index
    cdef int word
    cdef int offset
    cdef uint64_t mask
    memset(board, 0, sizeof(Board))
    if ply == 0:
        for piece in range(PIECE_TYPE_COUNT):
            board.pieces[piece][0] = rule.root_pieces[piece][0]
            board.pieces[piece][1] = rule.root_pieces[piece][1]
        board.side = rule.root_side
    else:
        offset = (ply - 1) * PIECE_TYPE_COUNT * 2
        for piece in range(PIECE_TYPE_COUNT):
            board.pieces[piece][0] = rule.entry_pieces[offset + piece * 2]
            board.pieces[piece][1] = rule.entry_pieces[offset + piece * 2 + 1]
        board.side = rule.entry_side[ply - 1]
    for piece in range(PIECE_TYPE_COUNT):
        board.color_mask[piece // PIECES_PER_SIDE][0] |= board.pieces[piece][0]
        board.color_mask[piece // PIECES_PER_SIDE][1] |= board.pieces[piece][1]
    for square_index in range(SQUARE_COUNT):
        board.square_piece[square_index] = -1
    for piece in range(PIECE_TYPE_COUNT):
        for word in range(2):
            mask = board.pieces[piece][word]
            while mask:
                square_index = cc_ctz64(mask) + word * 64
                if square_index < SQUARE_COUNT:
                    board.square_piece[square_index] = piece
                mask &= mask - 1


cdef bint moved_piece_attacks(
    Board* board,
    int piece,
    int source,
    int target,
) noexcept nogil:
    cdef int piece_type = piece % PIECES_PER_SIDE
    cdef int source_row = source // BOARD_WIDTH
    cdef int source_col = source % BOARD_WIDTH
    cdef int target_row = target // BOARD_WIDTH
    cdef int target_col = target % BOARD_WIDTH
    cdef int row_delta = target_row - source_row
    cdef int col_delta = target_col - source_col
    cdef int leg_row
    cdef int leg_col
    cdef int direction
    cdef int index
    cdef int square_index
    cdef int blockers = 0
    if piece_type == HORSE:
        if not (
            (abs(row_delta) == 2 and abs(col_delta) == 1)
            or (abs(row_delta) == 1 and abs(col_delta) == 2)
        ):
            return False
        if abs(row_delta) == 2:
            leg_row = source_row + (1 if row_delta > 0 else -1)
            leg_col = source_col
        else:
            leg_row = source_row
            leg_col = source_col + (1 if col_delta > 0 else -1)
        return board.square_piece[leg_row * BOARD_WIDTH + leg_col] < 0
    if piece_type != ROOK and piece_type != CANNON:
        return False
    for direction in range(4):
        blockers = 0
        for index in range(RAY_COUNT[source][direction]):
            square_index = RAY_SQUARE[source][direction][index]
            if square_index == target:
                if piece_type == ROOK:
                    return blockers == 0
                return blockers == 1
            if board.square_piece[square_index] >= 0:
                blockers += 1
                if blockers > 1:
                    break
    return False


cdef bint is_simplified_chase(
    Board* board,
    int attacker_piece,
    int attacker_square,
    int target_square,
) noexcept nogil:
    cdef int attacker_type = attacker_piece % PIECES_PER_SIDE
    cdef int captured = board.square_piece[target_square]
    cdef int target_type
    cdef int target_color
    cdef int target_row
    cdef bint crossed
    cdef bint protected
    if captured < 0:
        return False
    if captured // PIECES_PER_SIDE == attacker_piece // PIECES_PER_SIDE:
        return False
    if not moved_piece_attacks(
        board,
        attacker_piece,
        attacker_square,
        target_square,
    ):
        return False
    target_type = captured % PIECES_PER_SIDE
    target_color = captured // PIECES_PER_SIDE
    target_row = target_square // BOARD_WIDTH
    crossed = (
        target_row >= 5 if target_color == RED else target_row <= 4
    )
    protected = is_attacked(board, target_square, target_color) != 0
    if attacker_type == HORSE:
        if target_type == ROOK:
            return True
        return (
            (target_type == CANNON or target_type == PAWN)
            and (target_type != PAWN or crossed)
            and protected
        )
    if attacker_type == CANNON:
        if target_type == ROOK:
            return True
        return (
            (target_type == HORSE or target_type == PAWN)
            and (target_type != PAWN or crossed)
            and protected
        )
    if attacker_type == ROOK:
        return (
            (
                target_type == HORSE
                or target_type == CANNON
                or target_type == PAWN
            )
            and (target_type != PAWN or crossed)
            and protected
        )
    return False


cdef int cycle_action(
    RuleState* rule,
    int previous_ply,
    int wanted_color,
) noexcept nogil:
    cdef Board board
    cdef int identities[SQUARE_COUNT]
    cdef uint8_t possible[SQUARE_COUNT]
    cdef uint8_t found[SQUARE_COUNT]
    cdef int next_identity = 0
    cdef int square_index
    cdef int entry
    cdef int move
    cdef int mover
    cdef int source
    cdef int target
    cdef int moving_identity
    cdef int identity
    cdef bint has_move = False
    cdef bint all_check = True
    cdef bint chase_possible = True
    for square_index in range(SQUARE_COUNT):
        identities[square_index] = -1
        possible[square_index] = 0
    load_rule_position(rule, previous_ply, &board)
    for square_index in range(SQUARE_COUNT):
        if board.square_piece[square_index] >= 0:
            identities[square_index] = next_identity
            if next_identity < SQUARE_COUNT:
                possible[next_identity] = 1
            next_identity += 1
    for entry in range(previous_ply, rule.entry_count):
        move = rule.entry_move[entry]
        if move == NO_MOVE:
            return 0
        source = move_from(move)
        target = move_to(move)
        mover = rule.entry_mover[entry]
        moving_identity = identities[source]
        identities[source] = -1
        identities[target] = moving_identity
        if mover != wanted_color:
            continue
        has_move = True
        if rule.entry_gave_check[entry]:
            chase_possible = False
            continue
        all_check = False
        load_rule_position(rule, entry + 1, &board)
        for square_index in range(SQUARE_COUNT):
            found[square_index] = 0
        for square_index in range(SQUARE_COUNT):
            identity = identities[square_index]
            if identity < 0:
                continue
            if is_simplified_chase(
                &board,
                move_piece(move),
                target,
                square_index,
            ):
                found[identity] = 1
        for square_index in range(next_identity):
            possible[square_index] &= found[square_index]
    if not has_move:
        return 0
    if all_check:
        return 1
    if not chase_possible:
        return 0
    for square_index in range(next_identity):
        if possible[square_index]:
            return 2
    return 0


cdef inline bint check_stop_nogil(Search* search) noexcept nogil:
    cdef PyObject* result
    cdef double now
    cdef int truth

    if search.node_limit >= 0 and search.nodes >= search.node_limit:
        search.stopped = 1
        return False
    if (
        (search.has_deadline or search.stop_callback != NULL)
        and (
            search.node_limit >= 0
            or (search.nodes & 255) == 0
        )
    ):
        with gil:
            if search.has_deadline:
                result = PyObject_CallNoArgs(search.perf_counter_func)
                if result == NULL:
                    PyErr_Clear()
                    search.callback_error = 1
                    search.stopped = 1
                else:
                    now = PyFloat_AsDouble(result)
                    Py_DECREF(result)
                    if now >= search.deadline:
                        search.stopped = 1
            if not search.stopped and search.stop_callback != NULL:
                result = PyObject_CallNoArgs(search.stop_callback)
                if result == NULL:
                    PyErr_Clear()
                    search.callback_error = 1
                    search.stopped = 1
                else:
                    truth = PyObject_IsTrue(result)
                    Py_DECREF(result)
                    if truth < 0:
                        PyErr_Clear()
                        search.callback_error = 1
                        search.stopped = 1
                    elif truth:
                        search.stopped = 1
        return not search.stopped
    return True


cdef void _initialize_search_rule(Search* search, Board* board) noexcept nogil:
    cdef int index
    search.rule.root_hash = board.hash
    search.rule.root_side = board.side
    for index in range(PIECE_TYPE_COUNT):
        search.rule.root_pieces[index][0] = board.pieces[index][0]
        search.rule.root_pieces[index][1] = board.pieces[index][1]
    search.rule.entry_count = 0
    search.rule.active_start = 0
    search.rule.capture_age = 0
    occ_clear(search)


cdef void initialize_board(Board* board, object position):
    cdef int piece
    cdef int word
    cdef int square_index
    cdef uint64_t mask
    cdef object piece_value
    for piece in range(PIECE_TYPE_COUNT):
        piece_value = position.pieces[piece]
        board.pieces[piece][0] = <uint64_t>(piece_value & 0xFFFFFFFFFFFFFFFF)
        board.pieces[piece][1] = <uint64_t>(piece_value >> 64)
    for word in range(2):
        board.color_mask[RED][word] = 0
        board.color_mask[BLACK][word] = 0
    for square_index in range(SQUARE_COUNT):
        board.square_piece[square_index] = -1
    for piece in range(PIECE_TYPE_COUNT):
        for word in range(2):
            mask = board.pieces[piece][word]
            board.color_mask[piece // PIECES_PER_SIDE][word] |= mask
            while mask:
                square_index = cc_ctz64(mask) + word * 64
                if square_index < SQUARE_COUNT:
                    board.square_piece[square_index] = piece
                mask &= mask - 1
    board.side = <int8_t>position.side
    board.halfmove_clock = <int32_t>position.halfmove_clock
    board.fullmove_number = <int32_t>position.fullmove_number
    board.hash = <uint64_t>position.zobrist_hash


cdef void _initialize_rule_state(
    Search* search,
    Board* board,
    object rule_history,
) except *:
    cdef int index
    cdef int entry
    cdef int offset
    cdef int count
    cdef object history_entries
    cdef object item
    cdef object move

    if rule_history is None:
        _initialize_search_rule(search, board)
        return

    current_key = rule_history.current_key
    if (
        current_key.zobrist_hash != board.hash
        or current_key.side != board.side
        or not board_matches_key(board, current_key)
    ):
        raise ValueError("search position does not match rule history")

    root_key = rule_history.root_key
    search.rule.root_hash = <uint64_t>root_key.zobrist_hash
    search.rule.root_side = <int8_t>root_key.side
    for index in range(PIECE_TYPE_COUNT):
        search.rule.root_pieces[index][0] = <uint64_t>(
            root_key.pieces[index] & 0xFFFFFFFFFFFFFFFF
        )
        search.rule.root_pieces[index][1] = <uint64_t>(
            root_key.pieces[index] >> 64
        )
    search.rule.active_start = <int32_t>rule_history._active_start
    search.rule.capture_age = <int32_t>rule_history._capture_age
    history_entries = rule_history.resolved_entries()
    count = len(history_entries)
    if count > MAX_HISTORY:
        raise RuntimeError("rule history is too long for the native search backend")
    search.rule.entry_count = count
    for entry in range(count):
        item = history_entries[entry]
        offset = entry * PIECE_TYPE_COUNT * 2
        move = item.move
        if move is None:
            search.rule.entry_move[entry] = NO_MOVE
        else:
            search.rule.entry_move[entry] = encode_move(
                move.piece,
                move.from_square,
                move.to_square,
            )
        search.rule.entry_mover[entry] = <int8_t>item.mover
        search.rule.entry_gave_check[entry] = 1 if item.gave_check else 0
        search.rule.entry_hash[entry] = <uint64_t>item.key.zobrist_hash
        search.rule.entry_side[entry] = <int8_t>item.key.side
        for index in range(PIECE_TYPE_COUNT):
            search.rule.entry_pieces[offset + index * 2] = <uint64_t>(
                item.key.pieces[index] & 0xFFFFFFFFFFFFFFFF
            )
            search.rule.entry_pieces[offset + index * 2 + 1] = <uint64_t>(
                item.key.pieces[index] >> 64
            )
        search.rule.capture_age_before[entry] = <int32_t>rule_history._capture_age_before[entry]
        restore = rule_history._null_restore[entry]
        if restore is None:
            search.rule.restore_active_start[entry] = -1
        else:
            search.rule.restore_active_start[entry] = <int32_t>restore[0]
    occ_rebuild(search)


cdef bint board_matches_key(Board* board, object key) except *:
    cdef int index
    for index in range(PIECE_TYPE_COUNT):
        value = (
            (<object>board.pieces[index][1]) << 64
        ) | <object>board.pieces[index][0]
        if value != key.pieces[index]:
            return False
    return True


cdef inline int ray_nearest_square(
    uint64_t low,
    uint64_t high,
    bint high_first,
) noexcept nogil:
    if high_first:
        if high:
            return 64 + cc_msb64(high)
        if low:
            return cc_msb64(low)
        return -1
    if low:
        return cc_ctz64(low)
    if high:
        return 64 + cc_ctz64(high)
    return -1


cdef inline int is_attacked(Board* board, int target, int by_color) noexcept nogil:
    cdef int base = by_color * PIECES_PER_SIDE
    cdef int index
    cdef int source
    cdef int blocker
    cdef int direction
    cdef int first
    cdef int second
    cdef uint64_t occupancy_low
    cdef uint64_t occupancy_high
    cdef uint64_t ray_low
    cdef uint64_t ray_high
    if (
        PAWN_ATTACKERS[by_color][target][0] & board.pieces[base + PAWN][0]
        or PAWN_ATTACKERS[by_color][target][1] & board.pieces[base + PAWN][1]
    ):
        return 1
    if (
        KING_ATTACKERS[by_color][target][0] & board.pieces[base + KING][0]
        or KING_ATTACKERS[by_color][target][1] & board.pieces[base + KING][1]
    ):
        return 1
    if (
        ADVISOR_ATTACKERS[by_color][target][0] & board.pieces[base + ADVISOR][0]
        or ADVISOR_ATTACKERS[by_color][target][1] & board.pieces[base + ADVISOR][1]
    ):
        return 1
    if (
        ELEPHANT_ATTACKER_MASK[by_color][target][0]
        & board.pieces[base + ELEPHANT][0]
        or ELEPHANT_ATTACKER_MASK[by_color][target][1]
        & board.pieces[base + ELEPHANT][1]
    ):
        for index in range(ELEPHANT_ATTACKER_COUNT[by_color][target]):
            source = ELEPHANT_ATTACKER_SOURCE[by_color][target][index]
            blocker = ELEPHANT_ATTACKER_BLOCKER[by_color][target][index]
            if (
                board.square_piece[source] == base + ELEPHANT
                and board.square_piece[blocker] < 0
            ):
                return 1
    if (
        HORSE_ATTACKER_MASK[by_color][target][0]
        & board.pieces[base + HORSE][0]
        or HORSE_ATTACKER_MASK[by_color][target][1]
        & board.pieces[base + HORSE][1]
    ):
        for index in range(HORSE_ATTACKER_COUNT[by_color][target]):
            source = HORSE_ATTACKER_SOURCE[by_color][target][index]
            blocker = HORSE_ATTACKER_BLOCKER[by_color][target][index]
            if (
                board.square_piece[source] == base + HORSE
                and board.square_piece[blocker] < 0
            ):
                return 1
    occupancy_low = (
        board.color_mask[RED][0] | board.color_mask[BLACK][0]
    )
    occupancy_high = (
        board.color_mask[RED][1] | board.color_mask[BLACK][1]
    )
    for direction in range(4):
        ray_low = occupancy_low & RAY_MASK[target][direction][0]
        ray_high = occupancy_high & RAY_MASK[target][direction][1]
        first = ray_nearest_square(
            ray_low,
            ray_high,
            direction == 0 or direction == 2,
        )
        if first < 0:
            continue
        if board.square_piece[first] == base + ROOK:
            return 1
        if first < 64:
            ray_low &= ~(<uint64_t>1 << first)
        else:
            ray_high &= ~(<uint64_t>1 << (first - 64))
        second = ray_nearest_square(
            ray_low,
            ray_high,
            direction == 0 or direction == 2,
        )
        if second >= 0 and board.square_piece[second] == base + CANNON:
            return 1
    return 0


cdef inline int king_square(Board* board, int color) noexcept nogil:
    cdef uint64_t high = board.pieces[color * PIECES_PER_SIDE + KING][1]
    if high:
        return 64 + cc_msb64(high)
    return cc_msb64(board.pieces[color * PIECES_PER_SIDE + KING][0])


cdef inline int is_in_check(Board* board, int color) noexcept nogil:
    cdef int king = king_square(board, color)
    cdef int enemy_king = king_square(board, color ^ 1)
    cdef int king_row = king // BOARD_WIDTH
    cdef int king_col = king % BOARD_WIDTH
    cdef int enemy_row = enemy_king // BOARD_WIDTH
    cdef int enemy_col = enemy_king % BOARD_WIDTH
    cdef int direction
    cdef uint64_t occupancy_low
    cdef uint64_t occupancy_high
    if is_attacked(board, king, color ^ 1):
        return 1
    if king_col != enemy_col:
        return 0
    direction = 1 if enemy_row > king_row else 0
    occupancy_low = (
        board.color_mask[RED][0] | board.color_mask[BLACK][0]
    )
    occupancy_high = (
        board.color_mask[RED][1] | board.color_mask[BLACK][1]
    )
    return (
        1
        if ray_nearest_square(
            occupancy_low & RAY_MASK[king][direction][0],
            occupancy_high & RAY_MASK[king][direction][1],
            direction == 0,
        )
        == enemy_king
        else 0
    )


cdef inline void append_move(
    Search* search,
    int32_t* moves,
    int* count,
    int piece,
    int from_square,
    int to_square,
) noexcept nogil:
    if count[0] >= MAX_MOVES:
        search.overflow = 1
        return
    moves[count[0]] = encode_move(piece, from_square, to_square)
    count[0] += 1


cdef inline void append_move_bits(
    Search* search,
    int32_t* moves,
    int* count,
    int piece,
    int source,
    uint64_t low,
    uint64_t high,
    bint high_first,
) noexcept nogil:
    cdef int target
    if high_first:
        while high:
            target = 64 + cc_msb64(high)
            high ^= <uint64_t>1 << (target - 64)
            append_move(search, moves, count, piece, source, target)
        while low:
            target = cc_msb64(low)
            low ^= <uint64_t>1 << target
            append_move(search, moves, count, piece, source, target)
    else:
        while low:
            target = cc_ctz64(low)
            low &= low - 1
            append_move(search, moves, count, piece, source, target)
        while high:
            target = 64 + cc_ctz64(high)
            high &= high - 1
            append_move(search, moves, count, piece, source, target)


cdef int generate_moves(
    Search* search,
    int32_t* moves,
    bint captures_only,
) noexcept nogil:
    cdef Board* board = &search.board
    cdef int side = board.side
    cdef int base = side * PIECES_PER_SIDE
    cdef uint64_t mask
    cdef uint64_t targets
    cdef uint64_t targets_low
    cdef uint64_t targets_high
    cdef uint64_t occupancy_low
    cdef uint64_t occupancy_high
    cdef uint64_t ray_low
    cdef uint64_t ray_high
    cdef int source
    cdef int target
    cdef int word
    cdef int target_word
    cdef int index
    cdef int direction
    cdef int first
    cdef int second
    cdef int distance
    cdef int count = 0
    cdef int occupied_piece
    occupancy_low = board.color_mask[RED][0] | board.color_mask[BLACK][0]
    occupancy_high = board.color_mask[RED][1] | board.color_mask[BLACK][1]

    for word in range(2):
        mask = board.pieces[base + KING][word]
        while mask:
            source = cc_ctz64(mask) + word * 64
            mask &= mask - 1
            for target_word in range(2):
                if captures_only:
                    targets = KING_TARGETS[side][source][target_word] & board.color_mask[side ^ 1][target_word]
                else:
                    targets = KING_TARGETS[side][source][target_word] & ~board.color_mask[side][target_word]
                while targets:
                    target = cc_ctz64(targets) + target_word * 64
                    targets &= targets - 1
                    append_move(search, moves, &count, base + KING, source, target)

    for word in range(2):
        mask = board.pieces[base + ADVISOR][word]
        while mask:
            source = cc_ctz64(mask) + word * 64
            mask &= mask - 1
            for target_word in range(2):
                if captures_only:
                    targets = ADVISOR_TARGETS[side][source][target_word] & board.color_mask[side ^ 1][target_word]
                else:
                    targets = ADVISOR_TARGETS[side][source][target_word] & ~board.color_mask[side][target_word]
                while targets:
                    target = cc_ctz64(targets) + target_word * 64
                    targets &= targets - 1
                    append_move(search, moves, &count, base + ADVISOR, source, target)

    for word in range(2):
        mask = board.pieces[base + ELEPHANT][word]
        while mask:
            source = cc_ctz64(mask) + word * 64
            mask &= mask - 1
            for index in range(ELEPHANT_COUNT[side][source]):
                target = ELEPHANT_TARGET[side][source][index]
                occupied_piece = board.square_piece[target]
                if captures_only:
                    if occupied_piece < 0 or occupied_piece // PIECES_PER_SIDE == side:
                        continue
                elif occupied_piece >= 0 and occupied_piece // PIECES_PER_SIDE == side:
                    continue
                if board.square_piece[ELEPHANT_BLOCKER[side][source][index]] < 0:
                    append_move(search, moves, &count, base + ELEPHANT, source, target)

    for word in range(2):
        mask = board.pieces[base + HORSE][word]
        while mask:
            source = cc_ctz64(mask) + word * 64
            mask &= mask - 1
            for index in range(HORSE_COUNT[side][source]):
                target = HORSE_TARGET[side][source][index]
                occupied_piece = board.square_piece[target]
                if captures_only:
                    if occupied_piece < 0 or occupied_piece // PIECES_PER_SIDE == side:
                        continue
                elif occupied_piece >= 0 and occupied_piece // PIECES_PER_SIDE == side:
                    continue
                if board.square_piece[HORSE_BLOCKER[side][source][index]] < 0:
                    append_move(search, moves, &count, base + HORSE, source, target)

    for word in range(2):
        mask = board.pieces[base + PAWN][word]
        while mask:
            source = cc_ctz64(mask) + word * 64
            mask &= mask - 1
            for target_word in range(2):
                if captures_only:
                    targets = PAWN_TARGETS[side][source][target_word] & board.color_mask[side ^ 1][target_word]
                else:
                    targets = PAWN_TARGETS[side][source][target_word] & ~board.color_mask[side][target_word]
                while targets:
                    target = cc_ctz64(targets) + target_word * 64
                    targets &= targets - 1
                    append_move(search, moves, &count, base + PAWN, source, target)

    for word in range(2):
        mask = board.pieces[base + ROOK][word]
        while mask:
            source = cc_ctz64(mask) + word * 64
            mask &= mask - 1
            for direction in range(4):
                ray_low = occupancy_low & RAY_MASK[source][direction][0]
                ray_high = occupancy_high & RAY_MASK[source][direction][1]
                first = ray_nearest_square(
                    ray_low,
                    ray_high,
                    direction == 0 or direction == 2,
                )
                if captures_only:
                    if (
                        first < 0
                        or board.square_piece[first] // PIECES_PER_SIDE == side
                    ):
                        continue
                    if first < 64:
                        targets_low = <uint64_t>1 << first
                        targets_high = 0
                    else:
                        targets_low = 0
                        targets_high = <uint64_t>1 << (first - 64)
                else:
                    if first < 0:
                        distance = RAY_COUNT[source][direction]
                    else:
                        distance = RAY_SQUARE_INDEX[source][direction][first]
                    targets_low = RAY_PREFIX_MASK[source][direction][distance][0]
                    targets_high = RAY_PREFIX_MASK[source][direction][distance][1]
                    if (
                        first >= 0
                        and board.square_piece[first] // PIECES_PER_SIDE == side
                    ):
                        if first < 64:
                            targets_low &= ~(<uint64_t>1 << first)
                        else:
                            targets_high &= ~(<uint64_t>1 << (first - 64))
                append_move_bits(
                    search,
                    moves,
                    &count,
                    base + ROOK,
                    source,
                    targets_low,
                    targets_high,
                    direction == 0 or direction == 2,
                )

    for word in range(2):
        mask = board.pieces[base + CANNON][word]
        while mask:
            source = cc_ctz64(mask) + word * 64
            mask &= mask - 1
            for direction in range(4):
                ray_low = occupancy_low & RAY_MASK[source][direction][0]
                ray_high = occupancy_high & RAY_MASK[source][direction][1]
                first = ray_nearest_square(
                    ray_low,
                    ray_high,
                    direction == 0 or direction == 2,
                )
                if not captures_only:
                    if first < 0:
                        distance = RAY_COUNT[source][direction]
                    else:
                        distance = (
                            RAY_SQUARE_INDEX[source][direction][first] - 1
                        )
                    append_move_bits(
                        search,
                        moves,
                        &count,
                        base + CANNON,
                        source,
                        RAY_PREFIX_MASK[source][direction][distance][0],
                        RAY_PREFIX_MASK[source][direction][distance][1],
                        direction == 0 or direction == 2,
                    )
                if first < 0:
                    continue
                if first < 64:
                    ray_low &= ~(<uint64_t>1 << first)
                else:
                    ray_high &= ~(<uint64_t>1 << (first - 64))
                second = ray_nearest_square(
                    ray_low,
                    ray_high,
                    direction == 0 or direction == 2,
                )
                if (
                    second >= 0
                    and board.square_piece[second] // PIECES_PER_SIDE != side
                ):
                    append_move(
                        search,
                        moves,
                        &count,
                        base + CANNON,
                        source,
                        second,
                    )

    return count


cdef inline int nnue_local_square(
    int square_index,
    int perspective,
    int mirrored,
) noexcept nogil:
    cdef int local_square
    if perspective == RED:
        local_square = square_index
    else:
        local_square = SQUARE_COUNT - 1 - square_index
    if mirrored:
        local_square = (
            (local_square // BOARD_WIDTH) * BOARD_WIDTH
            + BOARD_WIDTH - 1
            - local_square % BOARD_WIDTH
        )
    return local_square


cdef inline uint8_t nnue_wants_mirror(
    Board* board,
    int perspective,
) noexcept nogil:
    cdef int king = king_square(board, perspective)
    cdef int local_col = king % BOARD_WIDTH
    if perspective == BLACK:
        local_col = BOARD_WIDTH - 1 - local_col
    return 1 if local_col == 5 else 0


cdef inline bint nnue_is_relation_piece(int piece) noexcept nogil:
    cdef int piece_type
    if piece < 0:
        return False
    piece_type = piece % PIECES_PER_SIDE
    return (
        piece_type == KING
        or piece_type == HORSE
        or piece_type == ROOK
        or piece_type == CANNON
    )


cdef inline int nnue_relation_target_index(
    int piece_type,
) noexcept nogil:
    if piece_type == ROOK:
        return 0
    if piece_type == HORSE:
        return 1
    if piece_type == CANNON:
        return 2
    if piece_type == KING:
        return 3
    return -1


cdef inline void nnue_record_relation(
    int32_t* counts,
    int attacker_color,
    int target_piece,
    int relation_features,
) noexcept nogil:
    cdef int target_color
    cdef int target_type
    cdef int target_index
    cdef int role
    if target_piece < 0:
        return
    target_color = target_piece // PIECES_PER_SIDE
    target_type = target_piece % PIECES_PER_SIDE
    target_index = nnue_relation_target_index(target_type)
    if target_index < 0:
        return
    if target_color == attacker_color:
        role = 2 + attacker_color
    else:
        role = attacker_color
    if relation_features == RELATION_AGGREGATE_FEATURES:
        counts[role] += 1
    else:
        counts[
            role * RELATION_TARGET_COUNT + target_index
        ] += 1


cdef void nnue_relation_source_counts(
    Board* board,
    int piece,
    int source,
    int32_t* counts,
    int relation_features,
) noexcept nogil:
    cdef int color = piece // PIECES_PER_SIDE
    cdef int piece_type = piece % PIECES_PER_SIDE
    cdef int direction
    cdef int distance
    cdef int target_square
    cdef int target_piece
    cdef int entry
    cdef int word
    cdef int count_width
    cdef uint64_t targets
    cdef bint screen_found
    count_width = (
        RELATION_ROLE_COUNT
        if relation_features == RELATION_AGGREGATE_FEATURES
        else RELATION_MAX_COUNT_WIDTH
    )
    memset(counts, 0, count_width * sizeof(int32_t))
    if piece_type == KING:
        for word in range(2):
            targets = KING_TARGETS[color][source][word]
            while targets:
                target_square = cc_ctz64(targets) + word * 64
                targets &= targets - 1
                if target_square < SQUARE_COUNT:
                    target_piece = board.square_piece[target_square]
                    if target_piece >= 0:
                        nnue_record_relation(
                            counts,
                            color,
                            target_piece,
                            relation_features,
                        )
        for direction in range(2):
            for distance in range(RAY_COUNT[source][direction]):
                target_square = RAY_SQUARE[source][direction][distance]
                target_piece = board.square_piece[target_square]
                if target_piece >= 0:
                    if (
                        distance > 0
                        and target_piece
                        == (color ^ 1) * PIECES_PER_SIDE + KING
                    ):
                        nnue_record_relation(
                            counts,
                            color,
                            target_piece,
                            relation_features,
                        )
                    break
    elif piece_type == HORSE:
        for entry in range(HORSE_COUNT[color][source]):
            if (
                board.square_piece[
                    HORSE_BLOCKER[color][source][entry]
                ]
                >= 0
            ):
                continue
            target_square = HORSE_TARGET[color][source][entry]
            target_piece = board.square_piece[target_square]
            if target_piece >= 0:
                nnue_record_relation(
                    counts,
                    color,
                    target_piece,
                    relation_features,
                )
    elif piece_type == ROOK:
        for direction in range(4):
            for distance in range(RAY_COUNT[source][direction]):
                target_square = RAY_SQUARE[source][direction][distance]
                target_piece = board.square_piece[target_square]
                if target_piece >= 0:
                    nnue_record_relation(
                        counts,
                        color,
                        target_piece,
                        relation_features,
                    )
                    break
    elif piece_type == CANNON:
        for direction in range(4):
            screen_found = False
            for distance in range(RAY_COUNT[source][direction]):
                target_square = RAY_SQUARE[source][direction][distance]
                target_piece = board.square_piece[target_square]
                if target_piece < 0:
                    continue
                if not screen_found:
                    screen_found = True
                    continue
                nnue_record_relation(
                    counts,
                    color,
                    target_piece,
                    relation_features,
                )
                break


cdef inline void nnue_change_relation_weight_row(
    NNUEState* nnue,
    int perspective,
    int row,
    int old_level,
    int new_level,
) noexcept nogil:
    cdef int index
    cdef float* accumulator
    cdef const float* old_weights
    cdef const float* new_weights
    accumulator = nnue.accumulators + perspective * nnue.feature_width
    if old_level == 0:
        new_weights = nnue.feature_weights + (
            row + new_level - 1
        ) * nnue.feature_width
        for index in range(nnue.feature_width):
            accumulator[index] += new_weights[index]
    elif new_level == 0:
        old_weights = nnue.feature_weights + (
            row + old_level - 1
        ) * nnue.feature_width
        for index in range(nnue.feature_width):
            accumulator[index] -= old_weights[index]
    else:
        old_weights = nnue.feature_weights + (
            row + old_level - 1
        ) * nnue.feature_width
        new_weights = nnue.feature_weights + (
            row + new_level - 1
        ) * nnue.feature_width
        for index in range(nnue.feature_width):
            accumulator[index] += (
                new_weights[index] - old_weights[index]
            )


cdef inline void nnue_change_relation_weight_pair(
    NNUEState* nnue,
    int red_row,
    int black_row,
    int old_level,
    int new_level,
) noexcept nogil:
    cdef int index
    cdef int width = nnue.feature_width
    cdef float* red_accumulator = nnue.accumulators
    cdef float* black_accumulator = nnue.accumulators + width
    cdef const float* old_red_weights
    cdef const float* new_red_weights
    cdef const float* old_black_weights
    cdef const float* new_black_weights
    if old_level == 0:
        new_red_weights = nnue.feature_weights + (
            red_row + new_level - 1
        ) * width
        new_black_weights = nnue.feature_weights + (
            black_row + new_level - 1
        ) * width
        for index in range(width):
            red_accumulator[index] += new_red_weights[index]
            black_accumulator[index] += new_black_weights[index]
    elif new_level == 0:
        old_red_weights = nnue.feature_weights + (
            red_row + old_level - 1
        ) * width
        old_black_weights = nnue.feature_weights + (
            black_row + old_level - 1
        ) * width
        for index in range(width):
            red_accumulator[index] -= old_red_weights[index]
            black_accumulator[index] -= old_black_weights[index]
    else:
        old_red_weights = nnue.feature_weights + (
            red_row + old_level - 1
        ) * width
        new_red_weights = nnue.feature_weights + (
            red_row + new_level - 1
        ) * width
        old_black_weights = nnue.feature_weights + (
            black_row + old_level - 1
        ) * width
        new_black_weights = nnue.feature_weights + (
            black_row + new_level - 1
        ) * width
        for index in range(width):
            red_accumulator[index] += (
                new_red_weights[index] - old_red_weights[index]
            )
            black_accumulator[index] += (
                new_black_weights[index] - old_black_weights[index]
            )


cdef inline void nnue_update_relation_weight_row(
    NNUEState* nnue,
    int perspective,
    int row,
    int old_count,
    int new_count,
) noexcept nogil:
    cdef int old_level
    cdef int new_level
    old_level = (
        old_count
        if old_count < RELATION_COUNT_LEVELS
        else RELATION_COUNT_LEVELS
    )
    new_level = (
        new_count
        if new_count < RELATION_COUNT_LEVELS
        else RELATION_COUNT_LEVELS
    )
    if old_level == new_level:
        return
    nnue_change_relation_weight_row(
        nnue,
        perspective,
        row,
        old_level,
        new_level,
    )


cdef void nnue_apply_relation_counts(
    NNUEState* nnue,
    const int32_t* old_counts,
    const int32_t* new_counts,
) noexcept nogil:
    cdef int role
    cdef int target
    cdef int physical_role
    cdef int row
    cdef int black_row
    cdef int old_level
    cdef int new_level
    cdef int32_t old_roles[RELATION_ROLE_COUNT]
    cdef int32_t new_roles[RELATION_ROLE_COUNT]
    if nnue.relation_features == RELATION_AGGREGATE_FEATURES:
        nnue_update_relation_weight_row(
            nnue, RED, 692, old_counts[0], new_counts[0]
        )
        nnue_update_relation_weight_row(
            nnue, RED, 695, old_counts[1], new_counts[1]
        )
        nnue_update_relation_weight_row(
            nnue, RED, 698, old_counts[2], new_counts[2]
        )
        nnue_update_relation_weight_row(
            nnue, RED, 701, old_counts[3], new_counts[3]
        )
        nnue_update_relation_weight_row(
            nnue, BLACK, 692, old_counts[1], new_counts[1]
        )
        nnue_update_relation_weight_row(
            nnue, BLACK, 695, old_counts[0], new_counts[0]
        )
        nnue_update_relation_weight_row(
            nnue, BLACK, 698, old_counts[3], new_counts[3]
        )
        nnue_update_relation_weight_row(
            nnue, BLACK, 701, old_counts[2], new_counts[2]
        )
        return
    for role in range(RELATION_ROLE_COUNT):
        old_roles[role] = 0
        new_roles[role] = 0
        for target in range(RELATION_TARGET_COUNT):
            old_roles[role] += old_counts[
                role * RELATION_TARGET_COUNT + target
            ]
            new_roles[role] += new_counts[
                role * RELATION_TARGET_COUNT + target
            ]
    for physical_role in range(RELATION_ROLE_COUNT):
        old_level = (
            old_roles[physical_role]
            if old_roles[physical_role] < RELATION_COUNT_LEVELS
            else RELATION_COUNT_LEVELS
        )
        new_level = (
            new_roles[physical_role]
            if new_roles[physical_role] < RELATION_COUNT_LEVELS
            else RELATION_COUNT_LEVELS
        )
        if old_level == new_level:
            continue
        nnue_change_relation_weight_pair(
            nnue,
            COMPACT_FEATURE_COUNT
            + physical_role * RELATION_COUNT_LEVELS,
            COMPACT_FEATURE_COUNT
            + (physical_role ^ 1) * RELATION_COUNT_LEVELS,
            old_level,
            new_level,
        )
    if nnue.relation_features != RELATION_WITH_TARGET_FEATURES:
        return
    for physical_role in range(RELATION_ROLE_COUNT):
        for target in range(RELATION_TARGET_COUNT):
            row = (
                COMPACT_FEATURE_COUNT
                + RELATION_AGGREGATE_FEATURES
                + (
                    physical_role * RELATION_TARGET_COUNT + target
                )
                * RELATION_COUNT_LEVELS
            )
            old_level = old_counts[
                physical_role * RELATION_TARGET_COUNT + target
            ]
            new_level = new_counts[
                physical_role * RELATION_TARGET_COUNT + target
            ]
            if old_level >= RELATION_COUNT_LEVELS:
                old_level = RELATION_COUNT_LEVELS
            if new_level >= RELATION_COUNT_LEVELS:
                new_level = RELATION_COUNT_LEVELS
            if old_level == new_level:
                continue
            black_row = (
                COMPACT_FEATURE_COUNT
                + RELATION_AGGREGATE_FEATURES
                + (
                    (physical_role ^ 1) * RELATION_TARGET_COUNT
                    + target
                )
                * RELATION_COUNT_LEVELS
            )
            nnue_change_relation_weight_pair(
                nnue,
                row,
                black_row,
                old_level,
                new_level,
            )


cdef inline int nnue_add_relation_candidate(
    NNUEState* nnue,
    int count,
    int piece,
    int before_square,
    int after_square,
) noexcept nogil:
    cdef int index
    if not nnue_is_relation_piece(piece):
        return count
    for index in range(count):
        if (
            nnue.relation_pieces[index] == piece
            and nnue.relation_before_squares[index] == before_square
        ):
            return count
    if count >= MAX_RELATION_SOURCES:
        return count
    nnue.relation_pieces[count] = piece
    nnue.relation_before_squares[count] = before_square
    nnue.relation_after_squares[count] = after_square
    return count + 1


cdef int nnue_relation_prepare(
    Board* board,
    NNUEState* nnue,
    int32_t move,
) noexcept nogil:
    cdef int piece = move_piece(move)
    cdef int from_square = move_from(move)
    cdef int to_square = move_to(move)
    cdef int captured = board.square_piece[to_square]
    cdef int count = 0
    cdef int change_index
    cdef int changed_square
    cdef int direction
    cdef int distance
    cdef int occupied_seen
    cdef int target_square
    cdef int target_piece
    cdef int color
    cdef int word
    cdef int index
    cdef int count_width
    cdef int count_index
    cdef uint64_t horses
    cdef int32_t contribution[RELATION_MAX_COUNT_WIDTH]
    count = nnue_add_relation_candidate(
        nnue,
        count,
        piece,
        from_square,
        to_square,
    )
    if captured >= 0:
        count = nnue_add_relation_candidate(
            nnue,
            count,
            captured,
            to_square,
            NO_SQUARE,
        )
    for change_index in range(2):
        changed_square = (
            from_square if change_index == 0 else to_square
        )
        for direction in range(4):
            occupied_seen = 0
            for distance in range(
                RAY_COUNT[changed_square][direction]
            ):
                target_square = RAY_SQUARE[
                    changed_square
                ][direction][distance]
                target_piece = board.square_piece[target_square]
                if target_piece < 0:
                    continue
                if (
                    target_square != from_square
                    and target_square != to_square
                ):
                    count = nnue_add_relation_candidate(
                        nnue,
                        count,
                        target_piece,
                        target_square,
                        target_square,
                    )
                occupied_seen += 1
                if occupied_seen >= 2:
                    break
        for color in range(2):
            for word in range(2):
                horses = (
                    board.pieces[color * PIECES_PER_SIDE + HORSE][word]
                    & HORSE_RELATION_SOURCES[changed_square][word]
                )
                while horses:
                    target_square = cc_ctz64(horses) + word * 64
                    horses &= horses - 1
                    if (
                        target_square < SQUARE_COUNT
                        and target_square != from_square
                        and target_square != to_square
                    ):
                        count = nnue_add_relation_candidate(
                            nnue,
                            count,
                            color * PIECES_PER_SIDE + HORSE,
                            target_square,
                            target_square,
                        )
    count_width = (
        RELATION_ROLE_COUNT
        if nnue.relation_features == RELATION_AGGREGATE_FEATURES
        else RELATION_MAX_COUNT_WIDTH
    )
    memset(
        nnue.relation_before_counts,
        0,
        count_width * sizeof(int32_t),
    )
    for index in range(count):
        if (
            board.square_piece[
                nnue.relation_before_squares[index]
            ]
            == nnue.relation_pieces[index]
        ):
            nnue_relation_source_counts(
                board,
                nnue.relation_pieces[index],
                nnue.relation_before_squares[index],
                contribution,
                nnue.relation_features,
            )
            for count_index in range(count_width):
                nnue.relation_before_counts[count_index] += (
                    contribution[count_index]
                )
    return count


cdef void nnue_relation_finish(
    Board* board,
    NNUEState* nnue,
    int source_count,
    int32_t* relation_delta,
) noexcept nogil:
    cdef int index
    cdef int count_width
    cdef int count_index
    cdef int32_t old_counts[RELATION_MAX_COUNT_WIDTH]
    cdef int32_t new_counts[RELATION_MAX_COUNT_WIDTH]
    cdef int32_t contribution[RELATION_MAX_COUNT_WIDTH]
    count_width = (
        RELATION_ROLE_COUNT
        if nnue.relation_features == RELATION_AGGREGATE_FEATURES
        else RELATION_MAX_COUNT_WIDTH
    )
    for count_index in range(count_width):
        old_counts[count_index] = nnue.relation_counts[count_index]
        new_counts[count_index] = (
            old_counts[count_index]
            - nnue.relation_before_counts[count_index]
        )
    for index in range(source_count):
        if (
            nnue.relation_after_squares[index] >= 0
            and board.square_piece[
                nnue.relation_after_squares[index]
            ]
            == nnue.relation_pieces[index]
        ):
            nnue_relation_source_counts(
                board,
                nnue.relation_pieces[index],
                nnue.relation_after_squares[index],
                contribution,
                nnue.relation_features,
            )
            for count_index in range(count_width):
                new_counts[count_index] += contribution[count_index]
    for count_index in range(count_width):
        relation_delta[count_index] = (
            new_counts[count_index] - old_counts[count_index]
        )
    nnue_apply_relation_counts(nnue, old_counts, new_counts)
    for count_index in range(count_width):
        nnue.relation_counts[count_index] = new_counts[count_index]


cdef void nnue_undo_relation_move(
    NNUEState* nnue,
    const int32_t* relation_delta,
) noexcept nogil:
    cdef int count_width
    cdef int count_index
    cdef int32_t old_counts[RELATION_MAX_COUNT_WIDTH]
    cdef int32_t new_counts[RELATION_MAX_COUNT_WIDTH]
    count_width = (
        RELATION_ROLE_COUNT
        if nnue.relation_features == RELATION_AGGREGATE_FEATURES
        else RELATION_MAX_COUNT_WIDTH
    )
    for count_index in range(count_width):
        old_counts[count_index] = nnue.relation_counts[count_index]
        new_counts[count_index] = (
            old_counts[count_index] - relation_delta[count_index]
        )
    nnue_apply_relation_counts(nnue, old_counts, new_counts)
    for count_index in range(count_width):
        nnue.relation_counts[count_index] = new_counts[count_index]


cdef void nnue_refresh_relations(
    NNUEState* nnue,
    Board* board,
) noexcept nogil:
    cdef int piece
    cdef int piece_type
    cdef int word
    cdef int square_index
    cdef int count_width
    cdef int count_index
    cdef uint64_t mask
    cdef int32_t zero_counts[RELATION_MAX_COUNT_WIDTH]
    cdef int32_t contribution[RELATION_MAX_COUNT_WIDTH]
    count_width = (
        RELATION_ROLE_COUNT
        if nnue.relation_features == RELATION_AGGREGATE_FEATURES
        else RELATION_MAX_COUNT_WIDTH
    )
    for count_index in range(count_width):
        zero_counts[count_index] = 0
        nnue.relation_counts[count_index] = 0
    for piece in range(PIECE_TYPE_COUNT):
        piece_type = piece % PIECES_PER_SIDE
        if (
            piece_type != KING
            and piece_type != HORSE
            and piece_type != ROOK
            and piece_type != CANNON
        ):
            continue
        for word in range(2):
            mask = board.pieces[piece][word]
            while mask:
                square_index = cc_ctz64(mask) + word * 64
                mask &= mask - 1
                if square_index < SQUARE_COUNT:
                    nnue_relation_source_counts(
                        board,
                        piece,
                        square_index,
                        contribution,
                        nnue.relation_features,
                    )
                    for count_index in range(count_width):
                        nnue.relation_counts[count_index] += (
                            contribution[count_index]
                        )
    nnue_apply_relation_counts(
        nnue,
        zero_counts,
        nnue.relation_counts,
    )


cdef inline bint nnue_bit_is_set(
    uint64_t low,
    uint64_t high,
    int square_index,
) noexcept nogil:
    if square_index < 64:
        return (low & (<uint64_t>1 << square_index)) != 0
    return (high & (<uint64_t>1 << (square_index - 64))) != 0


cdef inline void nnue_set_attack_bit(
    uint64_t* attacks_low,
    uint64_t* attacks_high,
    int square_index,
) noexcept nogil:
    if square_index < 64:
        attacks_low[0] |= <uint64_t>1 << square_index
    else:
        attacks_high[0] |= (
            <uint64_t>1 << (square_index - 64)
        )


cdef void nnue_relation_source_bitboard(
    Board* board,
    int piece,
    int source,
    int32_t* counts,
) noexcept nogil:
    cdef int color = piece // PIECES_PER_SIDE
    cdef int piece_type = piece % PIECES_PER_SIDE
    cdef int direction
    cdef int leg
    cdef int first
    cdef int second
    cdef int target_type
    cdef int target_index
    cdef uint64_t occupancy_low = (
        board.color_mask[RED][0] | board.color_mask[BLACK][0]
    )
    cdef uint64_t occupancy_high = (
        board.color_mask[RED][1] | board.color_mask[BLACK][1]
    )
    cdef uint64_t ray_low
    cdef uint64_t ray_high
    cdef uint64_t attacks_low = 0
    cdef uint64_t attacks_high = 0
    cdef uint64_t own_low
    cdef uint64_t own_high
    cdef uint64_t enemy_low
    cdef uint64_t enemy_high
    cdef int own_count
    cdef int enemy_count
    if piece_type == KING:
        attacks_low = KING_TARGETS[color][source][0]
        attacks_high = KING_TARGETS[color][source][1]
        for direction in range(2):
            ray_low = occupancy_low & RAY_MASK[source][direction][0]
            ray_high = occupancy_high & RAY_MASK[source][direction][1]
            first = ray_nearest_square(
                ray_low,
                ray_high,
                direction == 0,
            )
            if (
                first >= 0
                and first != RAY_SQUARE[source][direction][0]
                and board.square_piece[first]
                == (color ^ 1) * PIECES_PER_SIDE + KING
            ):
                nnue_set_attack_bit(
                    &attacks_low,
                    &attacks_high,
                    first,
                )
    elif piece_type == HORSE:
        for leg in range(HORSE_LEG_COUNT[source]):
            if board.square_piece[
                HORSE_LEG_SQUARE[source][leg]
            ] < 0:
                attacks_low |= HORSE_LEG_ATTACKS[source][leg][0]
                attacks_high |= HORSE_LEG_ATTACKS[source][leg][1]
    elif piece_type == ROOK:
        for direction in range(4):
            ray_low = occupancy_low & RAY_MASK[source][direction][0]
            ray_high = occupancy_high & RAY_MASK[source][direction][1]
            first = ray_nearest_square(
                ray_low,
                ray_high,
                direction == 0 or direction == 2,
            )
            if first >= 0:
                nnue_set_attack_bit(
                    &attacks_low,
                    &attacks_high,
                    first,
                )
    elif piece_type == CANNON:
        for direction in range(4):
            ray_low = occupancy_low & RAY_MASK[source][direction][0]
            ray_high = occupancy_high & RAY_MASK[source][direction][1]
            first = ray_nearest_square(
                ray_low,
                ray_high,
                direction == 0 or direction == 2,
            )
            if first < 0:
                continue
            if first < 64:
                ray_low &= ~(<uint64_t>1 << first)
            else:
                ray_high &= ~(<uint64_t>1 << (first - 64))
            second = ray_nearest_square(
                ray_low,
                ray_high,
                direction == 0 or direction == 2,
            )
            if second >= 0:
                nnue_set_attack_bit(
                    &attacks_low,
                    &attacks_high,
                    second,
                )
    for target_type in range(PIECES_PER_SIDE):
        target_index = nnue_relation_target_index(target_type)
        if target_index < 0:
            continue
        own_low = board.pieces[
            color * PIECES_PER_SIDE + target_type
        ][0]
        own_high = board.pieces[
            color * PIECES_PER_SIDE + target_type
        ][1]
        enemy_low = board.pieces[
            (color ^ 1) * PIECES_PER_SIDE + target_type
        ][0]
        enemy_high = board.pieces[
            (color ^ 1) * PIECES_PER_SIDE + target_type
        ][1]
        own_count = cc_popcount64(attacks_low & own_low)
        enemy_count = cc_popcount64(attacks_high & own_high)
        counts[
            (2 + color) * RELATION_TARGET_COUNT + target_index
        ] += own_count + enemy_count
        own_count = cc_popcount64(attacks_low & enemy_low)
        enemy_count = cc_popcount64(attacks_high & enemy_high)
        counts[
            color * RELATION_TARGET_COUNT + target_index
        ] += own_count + enemy_count


cdef void nnue_relation_counts_bitboard(
    Board* board,
    int relation_features,
    int32_t* counts,
) noexcept nogil:
    cdef int color
    cdef int piece_type
    cdef int piece
    cdef int word
    cdef int source
    cdef int role
    cdef uint64_t mask
    cdef int32_t split_counts[RELATION_MAX_COUNT_WIDTH]
    memset(
        split_counts,
        0,
        RELATION_MAX_COUNT_WIDTH * sizeof(int32_t),
    )
    for color in range(2):
        for piece_type in range(PIECES_PER_SIDE):
            if (
                piece_type != KING
                and piece_type != HORSE
                and piece_type != ROOK
                and piece_type != CANNON
            ):
                continue
            piece = color * PIECES_PER_SIDE + piece_type
            for word in range(2):
                mask = board.pieces[piece][word]
                while mask:
                    source = cc_ctz64(mask) + word * 64
                    mask &= mask - 1
                    if source < SQUARE_COUNT:
                        nnue_relation_source_bitboard(
                            board,
                            piece,
                            source,
                            split_counts,
                        )
    if relation_features == RELATION_AGGREGATE_FEATURES:
        for role in range(RELATION_ROLE_COUNT):
            counts[role] = (
                split_counts[role * RELATION_TARGET_COUNT]
                + split_counts[role * RELATION_TARGET_COUNT + 1]
                + split_counts[role * RELATION_TARGET_COUNT + 2]
                + split_counts[role * RELATION_TARGET_COUNT + 3]
            )
    else:
        for role in range(RELATION_MAX_COUNT_WIDTH):
            counts[role] = split_counts[role]


cdef inline void nnue_add_relation_projection_row(
    NNUEState* nnue,
    int half,
    int local_row,
) noexcept nogil:
    cdef int output_index
    cdef int offset = (
        (half * nnue.relation_features + local_row)
        * nnue.hidden1_width
    )
    cdef const float* projection = (
        nnue.relation_projection + offset
    )
    for output_index in range(nnue.hidden1_width):
        nnue.hidden1[output_index] += projection[output_index]


cdef void nnue_add_relation_hidden(
    NNUEState* nnue,
    Board* board,
    int side,
) noexcept nogil:
    cdef int perspective
    cdef int half
    cdef int role
    cdef int physical_role
    cdef int target
    cdef int count
    cdef int level
    cdef int local_row
    cdef int32_t counts[RELATION_MAX_COUNT_WIDTH]
    nnue_relation_counts_bitboard(
        board,
        nnue.relation_features,
        counts,
    )
    for perspective in range(2):
        half = 0 if perspective == side else 1
        for role in range(RELATION_ROLE_COUNT):
            physical_role = role if perspective == RED else role ^ 1
            if (
                nnue.relation_features
                == RELATION_AGGREGATE_FEATURES
            ):
                count = counts[physical_role]
            else:
                count = 0
                for target in range(RELATION_TARGET_COUNT):
                    count += counts[
                        physical_role * RELATION_TARGET_COUNT + target
                    ]
            if count <= 0:
                continue
            level = (
                count
                if count < RELATION_COUNT_LEVELS
                else RELATION_COUNT_LEVELS
            )
            local_row = (
                role * RELATION_COUNT_LEVELS + level - 1
            )
            nnue_add_relation_projection_row(
                nnue,
                half,
                local_row,
            )
        if nnue.relation_features != RELATION_WITH_TARGET_FEATURES:
            continue
        for role in range(RELATION_ROLE_COUNT):
            physical_role = role if perspective == RED else role ^ 1
            for target in range(RELATION_TARGET_COUNT):
                count = counts[
                    physical_role * RELATION_TARGET_COUNT + target
                ]
                if count <= 0:
                    continue
                level = (
                    count
                    if count < RELATION_COUNT_LEVELS
                    else RELATION_COUNT_LEVELS
                )
                local_row = (
                    RELATION_AGGREGATE_FEATURES
                    + (
                        role * RELATION_TARGET_COUNT + target
                    )
                    * RELATION_COUNT_LEVELS
                    + level
                    - 1
                )
                nnue_add_relation_projection_row(
                    nnue,
                    half,
                    local_row,
                )


cdef inline void nnue_add_piece(
    NNUEState* nnue,
    int piece,
    int square_index,
    float direction,
) noexcept nogil:
    cdef int color = piece // PIECES_PER_SIDE
    cdef int piece_type = piece % PIECES_PER_SIDE
    cdef int width = nnue.feature_width
    cdef int red_local_piece = piece_type if color == RED else PIECES_PER_SIDE + piece_type
    cdef int black_local_piece = piece_type if color == BLACK else PIECES_PER_SIDE + piece_type
    cdef int red_local_square = nnue_local_square(
        square_index,
        RED,
        nnue.mirrored[RED],
    )
    cdef int black_local_square = nnue_local_square(
        square_index,
        BLACK,
        nnue.mirrored[BLACK],
    )
    cdef int red_row
    cdef int black_row
    cdef const float* red_weights
    cdef const float* black_weights
    cdef float* red_accumulator = nnue.accumulators
    cdef float* black_accumulator = nnue.accumulators + width
    red_row = NNUE_COMPACT_INDEX[red_local_piece][red_local_square]
    black_row = NNUE_COMPACT_INDEX[black_local_piece][black_local_square]
    if red_row >= 0 and black_row >= 0:
        red_weights = nnue.feature_weights + red_row * width
        black_weights = nnue.feature_weights + black_row * width
        cc_nnue_add_two_rows(
            red_accumulator,
            red_weights,
            black_accumulator,
            black_weights,
            width,
            direction,
        )
    elif red_row >= 0:
        red_weights = nnue.feature_weights + red_row * width
        cc_nnue_add_row(
            red_accumulator,
            red_weights,
            width,
            direction,
        )
    elif black_row >= 0:
        black_weights = nnue.feature_weights + black_row * width
        cc_nnue_add_row(
            black_accumulator,
            black_weights,
            width,
            direction,
        )


cdef void nnue_refresh(NNUEState* nnue, Board* board) noexcept nogil:
    cdef int piece
    cdef int word
    cdef int square_index
    cdef uint64_t mask
    nnue.mirrored[RED] = nnue_wants_mirror(board, RED)
    nnue.mirrored[BLACK] = nnue_wants_mirror(board, BLACK)
    memset(nnue.accumulators, 0, 2 * nnue.feature_width * sizeof(float))
    for piece in range(PIECE_TYPE_COUNT):
        for word in range(2):
            mask = board.pieces[piece][word]
            while mask:
                square_index = cc_ctz64(mask) + word * 64
                if square_index < SQUARE_COUNT:
                    nnue_add_piece(nnue, piece, square_index, 1.0)
                mask &= mask - 1


cdef float nnue_forward(
    NNUEState* nnue,
    Board* board,
    int side,
) noexcept nogil:
    cdef int width = nnue.feature_width
    cdef int hidden1_width = nnue.hidden1_width
    cdef int hidden2_width = nnue.hidden2_width
    cdef const float* first = nnue.accumulators
    cdef const float* second = nnue.accumulators + width
    cdef int index
    cdef int output_index
    cdef float input_value
    cdef float total
    if side == BLACK:
        first = nnue.accumulators + width
        second = nnue.accumulators
    cc_nnue_initialize(nnue.hidden1, nnue.hidden1_bias, hidden1_width)
    cc_nnue_accumulate(
        nnue.hidden1,
        first,
        nnue.hidden1_weights,
        width,
        hidden1_width,
    )
    cc_nnue_accumulate(
        nnue.hidden1,
        second,
        nnue.hidden1_weights + width * hidden1_width,
        width,
        hidden1_width,
    )
    if nnue.relation_features:
        nnue_add_relation_hidden(nnue, board, side)
    for output_index in range(hidden1_width):
        if nnue.hidden1[output_index] < 0.0:
            nnue.hidden1[output_index] = 0.0
    cc_nnue_initialize(nnue.hidden2, nnue.hidden2_bias, hidden2_width)
    cc_nnue_accumulate(
        nnue.hidden2,
        nnue.hidden1,
        nnue.hidden2_weights,
        hidden1_width,
        hidden2_width,
    )
    for output_index in range(hidden2_width):
        if nnue.hidden2[output_index] < 0.0:
            nnue.hidden2[output_index] = 0.0
    total = nnue.output_bias[0]
    for index in range(hidden2_width):
        total += nnue.hidden2[index] * nnue.output_weights[index]
    return total


cdef void nnue_configure(NNUEState* nnue, object nnue_model) except *:
    cdef int feature_width = <int>nnue_model[0]
    cdef int hidden1_width = <int>nnue_model[1]
    cdef int hidden2_width = <int>nnue_model[2]
    cdef int feature_version
    cdef int relation_features
    cdef int feature_count
    cdef int local_row
    cdef int half
    cdef int hidden_index
    cdef int weight_index
    cdef int row
    cdef float total
    cdef const float[::1] feature_buffer
    cdef const float[::1] hidden1_weights_buffer
    cdef const float[::1] hidden1_bias_buffer
    cdef const float[::1] hidden2_weights_buffer
    cdef const float[::1] hidden2_bias_buffer
    cdef const float[::1] output_weights_buffer
    cdef const float[::1] output_bias_buffer
    if len(nnue_model) != 12:
        raise ValueError("NNUE model buffer count does not match")
    feature_version = <int>nnue_model[10]
    relation_features = <int>nnue_model[11]
    if (
        feature_width < 1
        or hidden1_width < 1
        or hidden2_width < 1
    ):
        raise ValueError("NNUE widths must be positive")
    if feature_version != COMPACT_FEATURE_VERSION:
        raise ValueError("unsupported NNUE feature version")
    if relation_features not in (0, RELATION_AGGREGATE_FEATURES):
        raise ValueError("unsupported NNUE relation block")
    feature_count = COMPACT_FEATURE_COUNT + relation_features
    feature_buffer = nnue_model[3]
    hidden1_weights_buffer = nnue_model[4]
    hidden1_bias_buffer = nnue_model[5]
    hidden2_weights_buffer = nnue_model[6]
    hidden2_bias_buffer = nnue_model[7]
    output_weights_buffer = nnue_model[8]
    output_bias_buffer = nnue_model[9]
    if (
        len(feature_buffer) != feature_count * feature_width
        or len(hidden1_weights_buffer)
        != 2 * feature_width * hidden1_width
        or len(hidden1_bias_buffer) != hidden1_width
        or len(hidden2_weights_buffer) != hidden1_width * hidden2_width
        or len(hidden2_bias_buffer) != hidden2_width
        or len(output_weights_buffer) != hidden2_width
        or len(output_bias_buffer) != 1
    ):
        raise ValueError("NNUE weight buffers do not match model widths")
    nnue.feature_version = feature_version
    nnue.relation_features = relation_features
    nnue.feature_width = feature_width
    nnue.input_width = 2 * feature_width
    nnue.hidden1_width = hidden1_width
    nnue.hidden2_width = hidden2_width
    nnue.feature_weights = &feature_buffer[0]
    nnue.hidden1_weights = &hidden1_weights_buffer[0]
    nnue.hidden1_bias = &hidden1_bias_buffer[0]
    nnue.hidden2_weights = &hidden2_weights_buffer[0]
    nnue.hidden2_bias = &hidden2_bias_buffer[0]
    nnue.output_weights = &output_weights_buffer[0]
    nnue.output_bias = &output_bias_buffer[0]
    nnue.accumulators = <float*>calloc(2 * feature_width, sizeof(float))
    nnue.hidden1 = <float*>calloc(hidden1_width, sizeof(float))
    nnue.hidden2 = <float*>calloc(hidden2_width, sizeof(float))
    if (
        nnue.accumulators == NULL
        or nnue.hidden1 == NULL
        or nnue.hidden2 == NULL
    ):
        raise MemoryError()
    if relation_features:
        nnue.relation_projection = <float*>calloc(
            2 * relation_features * hidden1_width,
            sizeof(float),
        )
        if nnue.relation_projection == NULL:
            raise MemoryError()
        for local_row in range(relation_features):
            row = COMPACT_FEATURE_COUNT + local_row
            for half in range(2):
                for hidden_index in range(hidden1_width):
                    total = 0.0
                    for weight_index in range(feature_width):
                        total += (
                            nnue.feature_weights[
                                row * feature_width + weight_index
                            ]
                            * nnue.hidden1_weights[
                                (
                                    half * feature_width
                                    + weight_index
                                )
                                * hidden1_width
                                + hidden_index
                            ]
                        )
                    nnue.relation_projection[
                        (
                            half * relation_features + local_row
                        )
                        * hidden1_width
                        + hidden_index
                    ] = total


cdef inline void make_move(Board* board, int32_t move, Undo* undo) noexcept nogil:
    cdef int piece = move_piece(move)
    cdef int from_square = move_from(move)
    cdef int to_square = move_to(move)
    cdef int from_word = from_square >> 6
    cdef int to_word = to_square >> 6
    cdef uint64_t from_bit = <uint64_t>1 << (from_square & 63)
    cdef uint64_t to_bit = <uint64_t>1 << (to_square & 63)
    cdef int8_t captured = board.square_piece[to_square]
    cdef int moving_color = board.side
    cdef int perspective
    cdef int new_local_col
    cdef int new_mirror
    cdef uint8_t orientation_changed = 0
    cdef uint8_t flip = 0
    undo.move = move
    undo.captured = captured
    undo.side = board.side
    undo.halfmove_clock = board.halfmove_clock
    undo.fullmove_number = board.fullmove_number
    undo.hash = board.hash
    if (
        board.nnue != NULL
        and piece % PIECES_PER_SIDE == KING
    ):
        perspective = piece // PIECES_PER_SIDE
        new_local_col = to_square % BOARD_WIDTH
        if perspective == BLACK:
            new_local_col = BOARD_WIDTH - 1 - new_local_col
        new_mirror = 1 if new_local_col == 5 else 0
        if new_mirror != board.nnue.mirrored[perspective]:
            orientation_changed = 1
            flip = 1
    undo.nnue_flip = flip

    if board.nnue != NULL and not flip:
        if captured >= 0:
            nnue_add_piece(board.nnue, captured, to_square, -1.0)
        nnue_add_piece(board.nnue, piece, from_square, -1.0)
        nnue_add_piece(board.nnue, piece, to_square, 1.0)
    if captured >= 0:
        board.pieces[captured][to_word] &= ~to_bit
        board.color_mask[moving_color ^ 1][to_word] &= ~to_bit
    board.pieces[piece][from_word] &= ~from_bit
    board.pieces[piece][to_word] |= to_bit
    board.square_piece[from_square] = -1
    board.square_piece[to_square] = piece
    board.color_mask[moving_color][from_word] &= ~from_bit
    board.color_mask[moving_color][to_word] |= to_bit
    board.hash ^= (
        ZOBRIST_PIECE[piece][from_square]
        ^ ZOBRIST_PIECE[piece][to_square]
        ^ ZOBRIST_SIDE
    )
    if captured >= 0:
        board.hash ^= ZOBRIST_PIECE[captured][to_square]
    if captured >= 0 or piece % PIECES_PER_SIDE == PAWN:
        board.halfmove_clock = 0
    else:
        board.halfmove_clock += 1
    if board.side == BLACK:
        board.fullmove_number += 1
    board.side ^= 1
    if board.nnue != NULL and flip:
        nnue_refresh(board.nnue, board)
        if orientation_changed:
            board.nnue.flips += 1
        board.nnue.refreshes += 1


cdef inline void unmake_move(Board* board, Undo* undo) noexcept nogil:
    cdef int piece = move_piece(undo.move)
    cdef int from_square = move_from(undo.move)
    cdef int to_square = move_to(undo.move)
    cdef int captured = undo.captured
    cdef int moving_color = undo.side
    cdef int from_word = from_square >> 6
    cdef int to_word = to_square >> 6
    cdef uint64_t from_bit = <uint64_t>1 << (from_square & 63)
    cdef uint64_t to_bit = <uint64_t>1 << (to_square & 63)
    if board.nnue != NULL and not undo.nnue_flip:
        nnue_add_piece(board.nnue, piece, to_square, -1.0)
        nnue_add_piece(board.nnue, piece, from_square, 1.0)
        if captured >= 0:
            nnue_add_piece(board.nnue, captured, to_square, 1.0)
    board.pieces[piece][to_word] &= ~to_bit
    board.pieces[piece][from_word] |= from_bit
    board.square_piece[from_square] = piece
    board.square_piece[to_square] = captured
    board.color_mask[moving_color][to_word] &= ~to_bit
    board.color_mask[moving_color][from_word] |= from_bit
    if captured >= 0:
        board.pieces[captured][to_word] |= to_bit
        board.color_mask[moving_color ^ 1][to_word] |= to_bit
    board.side = undo.side
    board.halfmove_clock = undo.halfmove_clock
    board.fullmove_number = undo.fullmove_number
    board.hash = undo.hash
    if board.nnue != NULL and undo.nnue_flip:
        nnue_refresh(board.nnue, board)
        board.nnue.refreshes += 1


cdef inline void make_null(Board* board, Undo* undo) noexcept nogil:
    undo.move = NO_MOVE
    undo.captured = -1
    undo.side = board.side
    undo.halfmove_clock = board.halfmove_clock
    undo.fullmove_number = board.fullmove_number
    undo.hash = board.hash
    undo.nnue_flip = 0
    board.halfmove_clock += 1
    if board.side == BLACK:
        board.fullmove_number += 1
    board.side ^= 1
    board.hash ^= ZOBRIST_SIDE


cdef inline void unmake_null(Board* board, Undo* undo) noexcept nogil:
    board.side = undo.side
    board.halfmove_clock = undo.halfmove_clock
    board.fullmove_number = undo.fullmove_number
    board.hash = undo.hash


cdef inline int _unblocked_horse_legs(Board* board, int color) noexcept nogil:
    cdef uint64_t horses
    cdef int word
    cdef int square_index
    cdef int direction
    cdef int leg
    cdef int total = 0

    for word in range(2):
        horses = board.pieces[color * PIECES_PER_SIDE + HORSE][word]
        while horses:
            square_index = cc_ctz64(horses) + word * 64
            horses &= horses - 1
            for direction in range(4):
                leg = HORSE_LEG[color][square_index][direction]
                if leg == 255:
                    break
                if board.square_piece[leg] < 0:
                    total += 1
    return total


cdef inline int _rook_open_directions(Board* board, int color) noexcept nogil:
    cdef uint64_t rooks
    cdef int word
    cdef int square_index
    cdef int direction
    cdef int target
    cdef int total = 0

    for word in range(2):
        rooks = board.pieces[color * PIECES_PER_SIDE + ROOK][word]
        while rooks:
            square_index = cc_ctz64(rooks) + word * 64
            rooks &= rooks - 1
            for direction in range(4):
                if RAY_COUNT[square_index][direction] == 0:
                    continue
                target = RAY_SQUARE[square_index][direction][0]
                if board.square_piece[target] < 0:
                    total += 1
    return total


cdef inline int32_t evaluate_board(Board* board) noexcept nogil:
    cdef int piece
    cdef int word
    cdef int square_index
    cdef int piece_count
    cdef int phase_pieces = 0
    cdef int cannon_balance = 0
    cdef int reduction
    cdef uint64_t mask
    cdef int32_t total = 0
    cdef float score
    cdef double rounded
    if board.nnue != NULL:
        score = nnue_forward(board.nnue, board, board.side)
        rounded = nearbyint(<double>score)
        if rounded > NNUE_SCORE_LIMIT:
            return NNUE_SCORE_LIMIT
        if rounded < -NNUE_SCORE_LIMIT:
            return -NNUE_SCORE_LIMIT
        return <int32_t>rounded
    for piece in range(PIECE_TYPE_COUNT):
        piece_count = 0
        for word in range(2):
            mask = board.pieces[piece][word]
            while mask:
                square_index = cc_ctz64(mask) + word * 64
                if square_index < SQUARE_COUNT:
                    total += PIECE_SQUARE[square_index][piece]
                    piece_count += 1
                mask &= mask - 1
        if (
            piece % PIECES_PER_SIDE == ROOK
            or piece % PIECES_PER_SIDE == HORSE
            or piece % PIECES_PER_SIDE == CANNON
        ):
            phase_pieces += piece_count
        if piece == CANNON:
            cannon_balance += piece_count
        elif piece == PIECES_PER_SIDE + CANNON:
            cannon_balance -= piece_count
    total += 10 * (
        _unblocked_horse_legs(board, RED)
        - _unblocked_horse_legs(board, BLACK)
    )
    total += 8 * (
        _rook_open_directions(board, RED)
        - _rook_open_directions(board, BLACK)
    )
    if cannon_balance:
        reduction = (50 * (12 - phase_pieces) + 6) // 12
        total -= reduction * cannon_balance
    if board.side == RED:
        return total
    return -total


cdef inline int32_t score_from_table(int32_t score, int ply) noexcept nogil:
    if score >= MATE_DISTANCE_THRESHOLD:
        return score - ply
    if score <= -MATE_DISTANCE_THRESHOLD:
        return score + ply
    return score


cdef inline int32_t score_to_table(int32_t score, int ply) noexcept nogil:
    if score >= MATE_DISTANCE_THRESHOLD:
        return score + ply
    if score <= -MATE_DISTANCE_THRESHOLD:
        return score - ply
    return score


cdef inline bint tt_probe(Search* search, uint64_t key, TTEntry* entry) noexcept nogil:
    cdef int index
    cdef uint8_t meta
    cdef uint8_t recapture
    cdef int32_t score
    cdef int16_t depth
    cdef uint32_t best_move
    cdef TTRecord* record
    cdef TTPrivateRecord* private_record
    if rule_critical(search):
        return False
    index = <int>(key & search.tt_mask)
    if search.tt_entries != NULL:
        record = &search.tt_entries[index]
        meta = record.meta
        if not (meta & 1) or record.key != key:
            return False
        score = record.score
        depth = record.depth
        best_move = record.move
        recapture = record.recapture
    else:
        private_record = &search.tt_private_entries[index]
        meta = private_record.meta
        if not (meta & 1) or private_record.key != key:
            return False
        score = private_record.score
        depth = private_record.depth
        best_move = private_record.move
        recapture = private_record.recapture
    entry.key = key
    entry.score = score
    entry.depth = depth
    entry.bound = (meta >> 1) & 3
    entry.extensions_left = (meta >> 3) & 1
    entry.best_move = best_move
    entry.recapture_square = recapture
    if entry.recapture_square == 255:
        entry.recapture_square = NO_SQUARE
    return True


cdef inline bint tt_probe_peer(
    Search* search,
    int peer_index,
    uint64_t key,
    TTEntry* entry,
) noexcept nogil:
    cdef int index
    cdef uint64_t version
    cdef uint8_t meta
    cdef uint64_t stored_key
    cdef uint8_t recapture
    cdef TTRecord* record
    if not search.has_peer_table:
        return False
    search.peer_tt_probes += 1
    if rule_critical(search):
        return False
    index = <int>(key & search.peer_tt_masks[peer_index])
    record = &search.peer_tt_entries[peer_index][index]
    stored_key = cc_tt_load_u64(&record.key)
    if stored_key != key:
        return False
    search.peer_tt_key_matches += 1
    version = cc_tt_load_acquire_u64(&record.version)
    if version == 0:
        return False
    if version & 1:
        search.peer_tt_races += 1
        return False
    stored_key = cc_tt_load_u64(&record.key)
    meta = cc_tt_load_u8(&record.meta)
    entry.depth = cc_tt_load_i16(&record.depth)
    recapture = cc_tt_load_u8(&record.recapture)
    entry.score = cc_tt_load_i32(&record.score)
    entry.best_move = cc_tt_load_u32(&record.move)
    if (
        cc_tt_load_acquire_u64(&record.version)
        != version
    ):
        search.peer_tt_races += 1
        return False
    if (
        stored_key != key
        or not (meta & 1)
    ):
        return False
    entry.key = key
    entry.bound = (meta >> 1) & 3
    entry.extensions_left = (meta >> 3) & 1
    entry.recapture_square = (
        NO_SQUARE if recapture == 255 else <int>recapture
    )
    search.peer_tt_valid += 1
    return True


cdef inline void tt_store(
    Search* search,
    int32_t depth,
    int32_t score,
    int32_t bound,
    int32_t best_move,
    int ply,
    int extensions_left,
    int recapture_square,
) noexcept nogil:
    cdef int index
    cdef uint8_t meta
    cdef int old_depth
    cdef int old_extensions
    cdef int old_bound
    cdef uint16_t old_generation
    cdef bint same_key
    cdef uint64_t next_version
    cdef TTRecord* record
    cdef TTPrivateRecord* private_record
    if rule_critical(search):
        return
    index = <int>(search.board.hash & search.tt_mask)
    record = NULL
    private_record = NULL
    same_key = False
    old_depth = 0
    old_extensions = 0
    old_generation = 0
    if search.tt_entries != NULL:
        record = &search.tt_entries[index]
        meta = record.meta
        if meta & 1:
            same_key = record.key == search.board.hash
            old_depth = record.depth
            old_generation = record.age
    else:
        private_record = &search.tt_private_entries[index]
        meta = private_record.meta
        if meta & 1:
            same_key = private_record.key == search.board.hash
            old_depth = private_record.depth
            old_generation = private_record.age
    if meta & 1:
        old_extensions = (meta >> 3) & 1
        if old_generation == search.tt_generation or same_key:
            if old_depth > depth or (
                old_depth == depth
                and old_extensions > extensions_left
            ):
                return
            if (
                same_key
                and old_depth == depth
                and old_extensions == extensions_left
            ):
                old_bound = (meta >> 1) & 3
                if old_bound == TT_EXACT and bound != TT_EXACT:
                    return
    if search.tt_versioned:
        next_version = cc_tt_load_u64(&record.version) + 1
        cc_tt_store_release_u64(&record.version, next_version)
        cc_tt_store_u64(&record.key, search.board.hash)
        cc_tt_store_i32(
            &record.score,
            score_to_table(score, ply),
        )
        cc_tt_store_i16(&record.depth, <int16_t>depth)
        cc_tt_store_u32(
            &record.move,
            (<uint32_t>best_move) if best_move >= 0 else 0xFFFFFFFF,
        )
        cc_tt_store_u8(
            &record.recapture,
            (<uint8_t>recapture_square) if recapture_square >= 0 else 255,
        )
        cc_tt_store_u16(&record.age, search.tt_generation)
        cc_tt_store_u8(
            &record.meta,
            1
            | ((<uint8_t>bound & 3) << 1)
            | ((<uint8_t>extensions_left & 1) << 3),
        )
        cc_tt_store_release_u64(&record.version, next_version + 1)
    elif record != NULL:
        record.key = search.board.hash
        record.score = score_to_table(score, ply)
        record.depth = <int16_t>depth
        record.move = (<uint32_t>best_move if best_move >= 0 else 0xFFFFFFFF)
        record.recapture = (
            <uint8_t>recapture_square if recapture_square >= 0 else 255
        )
        record.age = search.tt_generation
        record.meta = (
            1
            | ((<uint8_t>bound & 3) << 1)
            | ((<uint8_t>extensions_left & 1) << 3)
        )
    else:
        private_record.key = search.board.hash
        private_record.score = score_to_table(score, ply)
        private_record.depth = <int16_t>depth
        private_record.move = (
            <uint32_t>best_move if best_move >= 0 else 0xFFFFFFFF
        )
        private_record.recapture = (
            <uint8_t>recapture_square if recapture_square >= 0 else 255
        )
        private_record.age = search.tt_generation
        private_record.meta = (
            1
            | ((<uint8_t>bound & 3) << 1)
            | ((<uint8_t>extensions_left & 1) << 3)
        )


cdef inline int32_t move_score(
    Search* search,
    int32_t move,
    int ply,
    int32_t root_best,
    int32_t tt_move,
) noexcept nogil:
    cdef int to_square = move_to(move)
    cdef int captured = search.board.square_piece[to_square]
    cdef int piece = move_piece(move)
    if move == root_best:
        return ROOT_MOVE_BONUS
    if move == tt_move:
        return TT_MOVE_BONUS
    if captured >= 0:
        return (
            CAPTURE_BONUS
            + PIECE_VALUE[captured % PIECES_PER_SIDE] * 10
            - PIECE_VALUE[piece % PIECES_PER_SIDE]
        )
    if move == search.killers[ply][0]:
        return KILLER_BONUS_0
    if move == search.killers[ply][1]:
        return KILLER_BONUS_1
    return search.history_scores[
        piece * SQUARE_COUNT + to_square
    ]


cdef int order_moves(
    Search* search,
    int32_t* moves,
    int count,
    int ply,
    int32_t root_best,
    int32_t tt_move,
) noexcept nogil:
    cdef int32_t scores[MAX_MOVES]
    cdef int32_t move
    cdef int32_t score
    cdef int32_t temp_move
    cdef int32_t temp_score
    cdef int index
    cdef int current
    for index in range(count):
        scores[index] = move_score(
            search,
            moves[index],
            ply,
            root_best,
            tt_move,
        )
    for index in range(1, count):
        move = moves[index]
        score = scores[index]
        current = index
        while current > 0 and score > scores[current - 1]:
            moves[current] = moves[current - 1]
            scores[current] = scores[current - 1]
            current -= 1
        moves[current] = move
        scores[current] = score
    return count


cdef void record_cutoff(
    Search* search,
    int32_t move,
    int depth,
    int ply,
) noexcept nogil:
    cdef int to_square = move_to(move)
    cdef int piece = move_piece(move)
    cdef int history_index
    cdef int value
    if search.board.square_piece[to_square] >= 0:
        return
    if move != search.killers[ply][0]:
        search.killers[ply][1] = search.killers[ply][0]
        search.killers[ply][0] = move
    history_index = piece * SQUARE_COUNT + to_square
    value = search.history_scores[history_index] + depth * depth
    if value > MAX_HISTORY_SCORE:
        value = MAX_HISTORY_SCORE
    search.history_scores[history_index] = value


cdef inline bint has_legal_move(
    Search* search,
    int32_t* moves,
    int count,
) noexcept nogil:
    cdef int index
    cdef int moving_color = search.board.side
    cdef int enemy_king_square = king_square(&search.board, moving_color ^ 1)
    cdef Undo undo
    for index in range(count):
        if move_to(moves[index]) == enemy_king_square:
            continue
        make_move(&search.board, moves[index], &undo)
        if not is_in_check(&search.board, moving_color):
            unmake_move(&search.board, &undo)
            return True
        unmake_move(&search.board, &undo)
    return False


cdef inline bint has_any_legal_move(Search* search) noexcept nogil:
    cdef int32_t moves[MAX_MOVES]
    cdef int count = generate_moves(search, moves, False)
    return has_legal_move(search, moves, count)


cdef inline bint can_null_move(
    Search* search,
    int depth,
    int32_t beta,
    bint previous_was_null,
) noexcept nogil:
    cdef int base
    if depth < NULL_MOVE_MIN_DEPTH:
        return False
    if previous_was_null:
        return False
    if rule_critical(search):
        return False
    if beta <= -MATE_DISTANCE_THRESHOLD or beta >= MATE_DISTANCE_THRESHOLD:
        return False
    if is_in_check(&search.board, search.board.side):
        return False
    base = search.board.side * PIECES_PER_SIDE
    return (
        search.board.pieces[base + HORSE][0]
        | search.board.pieces[base + ROOK][0]
        | search.board.pieces[base + CANNON][0]
        | search.board.pieces[base + HORSE][1]
        | search.board.pieces[base + ROOK][1]
        | search.board.pieces[base + CANNON][1]
    ) != 0


cdef int previous_occurrence_ply(Search* search) noexcept nogil:
    cdef int entry
    for entry in range(search.rule.entry_count - 2, search.rule.active_start - 1, -1):
        if entry_key_matches_board(&search.rule, entry, &search.board):
            return entry + 1
    if search.rule.active_start == 0 and root_key_equals(
        &search.rule,
        search.board.hash,
        search.board.side,
        &search.board.pieces[0][0],
    ):
        return 0
    return -1


cdef int32_t rule_result(Search* search, int ply) noexcept nogil:
    cdef bint repeated
    cdef bint natural_limit
    cdef int previous_ply
    cdef int red_action
    cdef int black_action
    cdef int loser = -1
    if ply == 0:
        return INFINITY + 1
    repeated = occurrence_count_current(search) >= SEARCH_REPETITION_LIMIT
    natural_limit = (
        search.natural_limit_enabled
        and search.rule.capture_age >= NATURAL_LIMIT_PLIES
    )
    if not repeated and not natural_limit:
        return INFINITY + 1
    if not has_any_legal_move(search):
        return -MATE_SCORE + ply
    if repeated:
        previous_ply = previous_occurrence_ply(search)
        if previous_ply < 0:
            return 0
        red_action = cycle_action(
            &search.rule,
            previous_ply,
            RED,
        )
        black_action = cycle_action(
            &search.rule,
            previous_ply,
            BLACK,
        )
        if red_action and black_action:
            return 0
        if red_action:
            loser = RED
        elif black_action:
            loser = BLACK
        if loser < 0:
            return 0
        if loser == search.board.side:
            return -MATE_SCORE + ply
        return MATE_SCORE - ply
    return 0


cdef int32_t quiescence(
    Search* search,
    int32_t alpha,
    int32_t beta,
    int ply,
    int quiescence_ply,
    int cycle_len,
) noexcept nogil:
    cdef int32_t moves[MAX_MOVES]
    cdef int move_count
    cdef int index
    cdef int moving_color
    cdef int enemy_king_square
    cdef int in_check
    cdef int next_cycle_len
    cdef int32_t best_score
    cdef int32_t score
    cdef int32_t child_score
    cdef int32_t move
    cdef Undo undo
    cdef bint legal_move_found = False
    cdef int path_index

    if ply >= MAX_PLY or cycle_len >= MAX_PLY:
        search.overflow = 1
        return 0
    search.nodes += 1
    if not check_stop_nogil(search):
        return 0
    clear_pv(search, ply)
    in_check = is_in_check(&search.board, search.board.side)
    if quiescence_ply >= MAX_QUIESCENCE_PLY and not in_check:
        return evaluate_board(&search.board)
    next_cycle_len = cycle_len
    if quiescence_ply >= MAX_QUIESCENCE_PLY:
        for path_index in range(cycle_len):
            if search.cycle_path[path_index] == search.board.hash:
                return 0
        search.cycle_path[cycle_len] = search.board.hash
        next_cycle_len = cycle_len + 1

    best_score = -INFINITY
    if not in_check:
        best_score = evaluate_board(&search.board)
        if best_score >= beta:
            return best_score
        if best_score > alpha:
            alpha = best_score
        move_count = generate_moves(search, moves, True)
    else:
        move_count = generate_moves(search, moves, False)
    if search.overflow:
        return 0
    order_moves(search, moves, move_count, ply, NO_MOVE, NO_MOVE)
    moving_color = search.board.side
    enemy_king_square = king_square(&search.board, moving_color ^ 1)
    for index in range(move_count):
        move = moves[index]
        if move_to(move) == enemy_king_square:
            continue
        make_move(&search.board, move, &undo)
        if is_in_check(&search.board, moving_color):
            unmake_move(&search.board, &undo)
            continue
        legal_move_found = True
        child_score = quiescence(
            search,
            -beta,
            -alpha,
            ply + 1,
            quiescence_ply + 1,
            next_cycle_len,
        )
        score = -child_score
        if search.stopped or search.overflow:
            unmake_move(&search.board, &undo)
            return 0
        if score > best_score:
            best_score = score
            update_pv(search, ply, move)
        unmake_move(&search.board, &undo)
        if score > alpha:
            alpha = score
        if alpha >= beta:
            record_cutoff(search, move, 1, ply)
            break

    if in_check and not legal_move_found:
        clear_pv(search, ply)
        return -MATE_SCORE + ply
    return best_score


cdef int32_t negamax(
    Search* search,
    int depth,
    int32_t alpha,
    int32_t beta,
    int ply,
    int32_t root_best,
    int extensions_left,
    int in_check,
    int recapture_square,
    bint previous_was_null,
) noexcept nogil:
    cdef int32_t moves[MAX_MOVES]
    cdef int move_count
    cdef int index
    cdef int32_t original_alpha
    cdef bint zero_window
    cdef TTEntry entry
    cdef TTEntry peer_entry
    cdef bint has_entry
    cdef bint has_peer_entry
    cdef int32_t tt_move = NO_MOVE
    cdef int32_t score
    cdef int32_t child_score
    cdef int32_t best_score
    cdef int32_t move
    cdef int32_t best_move = NO_MOVE
    cdef int node_in_check
    cdef int moving_color
    cdef int enemy_king_square
    cdef int legal_move_found = 0
    cdef int searched_moves = 0
    cdef int move_index
    cdef int peer_index
    cdef int gives_check
    cdef int immediate_recapture
    cdef int child_depth
    cdef int child_extensions
    cdef int child_recapture
    cdef bint can_reduce
    cdef bint first_legal_move
    cdef Undo undo
    cdef int32_t rule_score
    cdef bint node_rule_critical
    cdef int32_t filtered_moves[MAX_MOVES]
    cdef int filtered_count
    cdef int allowed_index
    cdef bint move_allowed
    cdef int64_t shared_bound

    if ply >= MAX_PLY:
        search.overflow = 1
        return 0
    search.nodes += 1
    if not check_stop_nogil(search):
        return 0
    clear_pv(search, ply)
    rule_score = rule_result(search, ply)
    if rule_score != INFINITY + 1:
        return rule_score
    if depth == 0:
        return quiescence(search, alpha, beta, ply, 0, 0)

    original_alpha = alpha
    zero_window = beta - alpha == 1
    has_entry = False
    if not (ply == 0 and search.root_move_count > 0):
        has_entry = tt_probe(search, search.board.hash, &entry)
    if has_entry:
        tt_move = (
            <int32_t>entry.best_move
            if entry.best_move != <uint32_t>0xFFFFFFFF
            else NO_MOVE
        )
        if (
            entry.depth >= depth
            and entry.extensions_left == extensions_left
            and entry.recapture_square == recapture_square
            and zero_window
        ):
            score = score_from_table(entry.score, ply)
            if entry.bound == TT_EXACT:
                return score
            if entry.bound == TT_LOWER and score >= beta:
                return score
            if entry.bound == TT_UPPER and score <= alpha:
                return score

    has_peer_entry = False
    if (
        search.has_peer_table
        and (not has_entry or entry.depth < depth)
        and not (ply == 0 and search.root_move_count > 0)
    ):
        for peer_index in range(search.peer_table_count):
            if tt_probe_peer(
                search,
                peer_index,
                search.board.hash,
                &peer_entry,
            ):
                has_peer_entry = True
                if peer_index > 0:
                    search.peer_fallback_valid += 1
                break
    if has_peer_entry:
        if (
            zero_window
            and peer_entry.depth >= depth
            and peer_entry.extensions_left == extensions_left
            and peer_entry.recapture_square == recapture_square
        ):
            score = score_from_table(peer_entry.score, ply)
            if peer_entry.bound == TT_EXACT:
                search.peer_tt_cutoffs += 1
                if peer_index > 0:
                    search.peer_fallback_cutoffs += 1
                return score
            if peer_entry.bound == TT_LOWER and score >= beta:
                search.peer_tt_cutoffs += 1
                if peer_index > 0:
                    search.peer_fallback_cutoffs += 1
                return score
            if peer_entry.bound == TT_UPPER and score <= alpha:
                search.peer_tt_cutoffs += 1
                if peer_index > 0:
                    search.peer_fallback_cutoffs += 1
                return score
        if (
            (not has_entry or peer_entry.depth > entry.depth)
            and peer_entry.best_move != <uint32_t>0xFFFFFFFF
        ):
            tt_move = <int32_t>peer_entry.best_move
            search.peer_tt_moves += 1

    move_count = generate_moves(search, moves, False)
    if search.overflow:
        return 0
    if ply == 0 and search.root_move_count > 0:
        filtered_count = 0
        for index in range(move_count):
            move = moves[index]
            move_allowed = False
            for allowed_index in range(search.root_move_count):
                if move == search.root_moves[allowed_index]:
                    move_allowed = True
                    break
            if move_allowed:
                filtered_moves[filtered_count] = move
                filtered_count += 1
        move_count = filtered_count
        for index in range(move_count):
            moves[index] = filtered_moves[index]
    if move_count == 0:
        return -MATE_SCORE + ply

    if can_null_move(search, depth, beta, previous_was_null):
        if not has_legal_move(search, moves, move_count):
            return -MATE_SCORE + ply
        moving_color = search.board.side
        make_null(&search.board, &undo)
        history_record_null(search, moving_color)
        child_score = negamax(
            search,
            depth - 1 - NULL_MOVE_REDUCTION,
            -beta,
            -beta + 1,
            ply + 1,
            NO_MOVE,
            extensions_left,
            0,
            NO_SQUARE,
            True,
        )
        history_pop(search)
        unmake_null(&search.board, &undo)
        if search.stopped or search.overflow:
            return 0
        score = -child_score
        if score >= beta:
            tt_store(
                search,
                depth,
                score,
                TT_LOWER,
                NO_MOVE,
                ply,
                extensions_left,
                NO_SQUARE,
            )
            return score

    if in_check < 0:
        node_in_check = is_in_check(&search.board, search.board.side)
    else:
        node_in_check = in_check
    node_rule_critical = rule_critical(search)
    order_moves(search, moves, move_count, ply, root_best, tt_move)

    best_score = -INFINITY
    best_move = NO_MOVE
    moving_color = search.board.side
    enemy_king_square = king_square(&search.board, moving_color ^ 1)

    for index in range(move_count):
        move = moves[index]
        if move_to(move) == enemy_king_square:
            continue
        if (
            ply == 0
            and search.root_bound != NULL
            and depth == search.root_bound_depth
        ):
            shared_bound = cc_bound_load(search.root_bound)
            if shared_bound > alpha:
                alpha = <int32_t>shared_bound
        make_move(&search.board, move, &undo)
        if is_in_check(&search.board, moving_color):
            unmake_move(&search.board, &undo)
            continue
        first_legal_move = searched_moves == 0
        move_index = searched_moves
        legal_move_found = 1
        searched_moves += 1
        gives_check = is_in_check(&search.board, search.board.side)
        history_record_move(
            search,
            move,
            moving_color,
            undo.captured,
            gives_check,
        )
        immediate_recapture = (
            recapture_square >= 0
            and undo.captured >= 0
            and move_to(move) == recapture_square
        )
        if (gives_check or immediate_recapture) and extensions_left > 0:
            child_depth = depth
            child_extensions = extensions_left - 1
        else:
            child_depth = depth - 1
            child_extensions = extensions_left
        if undo.captured >= 0:
            child_recapture = move_to(move)
        else:
            child_recapture = NO_SQUARE
        can_reduce = (
            not first_legal_move
            and ply > 0
            and zero_window
            and depth >= LATE_MOVE_REDUCTION_MIN_DEPTH
            and move_index >= LATE_MOVE_REDUCTION_MIN_INDEX
            and not node_in_check
            and not gives_check
            and undo.captured < 0
            and not node_rule_critical
            and move != tt_move
            and move != search.killers[ply][0]
            and move != search.killers[ply][1]
        )
        if can_reduce:
            child_score = negamax(
                search,
                child_depth - LATE_MOVE_REDUCTION_PLIES,
                -alpha - 1,
                -alpha,
                ply + 1,
                NO_MOVE,
                child_extensions,
                gives_check,
                child_recapture,
                False,
            )
            score = -child_score
            if search.stopped or search.overflow:
                history_pop(search)
                unmake_move(&search.board, &undo)
                return 0
            if score > alpha:
                child_score = negamax(
                    search,
                    child_depth,
                    -beta,
                    -alpha,
                    ply + 1,
                    NO_MOVE,
                    child_extensions,
                    gives_check,
                    child_recapture,
                    False,
                )
                score = -child_score
        elif first_legal_move:
            child_score = negamax(
                search,
                child_depth,
                -beta,
                -alpha,
                ply + 1,
                NO_MOVE,
                child_extensions,
                gives_check,
                child_recapture,
                False,
            )
            score = -child_score
        else:
            child_score = negamax(
                search,
                child_depth,
                -alpha - 1,
                -alpha,
                ply + 1,
                NO_MOVE,
                child_extensions,
                gives_check,
                child_recapture,
                False,
            )
            score = -child_score
            if search.stopped or search.overflow:
                history_pop(search)
                unmake_move(&search.board, &undo)
                return 0
            if alpha < score < beta:
                child_score = negamax(
                    search,
                    child_depth,
                    -beta,
                    -alpha,
                    ply + 1,
                    NO_MOVE,
                    child_extensions,
                    gives_check,
                    child_recapture,
                    False,
                )
                score = -child_score

        if search.stopped or search.overflow:
            history_pop(search)
            unmake_move(&search.board, &undo)
            return 0
        if score > best_score:
            best_score = score
            best_move = move
            update_pv(search, ply, move)
        history_pop(search)
        unmake_move(&search.board, &undo)
        if score > alpha:
            alpha = score
            if (
                ply == 0
                and search.root_bound != NULL
                and depth == search.root_bound_depth
            ):
                if cc_bound_raise(search.root_bound, score):
                    search.root_improved = 1
        if alpha >= beta:
            record_cutoff(search, move, depth, ply)
            break

    if not legal_move_found:
        clear_pv(search, ply)
        return -MATE_SCORE + ply

    if best_score >= beta:
        bound = TT_LOWER
    elif best_score <= original_alpha:
        bound = TT_UPPER
    else:
        bound = TT_EXACT
    if not (ply == 0 and search.root_move_count > 0):
        tt_store(
            search,
            depth,
            best_score,
            bound,
            best_move,
            ply,
            extensions_left,
            recapture_square,
        )
    return best_score


cdef int32_t legal_fallback(Search* search) noexcept nogil:
    cdef int32_t moves[MAX_MOVES]
    cdef int count = generate_moves(search, moves, False)
    cdef int index
    cdef int moving_color = search.board.side
    cdef int enemy_king_square = king_square(&search.board, moving_color ^ 1)
    cdef Undo undo
    cdef int allowed_index
    cdef bint move_allowed
    for index in range(count):
        if move_to(moves[index]) == enemy_king_square:
            continue
        if search.root_move_count > 0:
            move_allowed = False
            for allowed_index in range(search.root_move_count):
                if moves[index] == search.root_moves[allowed_index]:
                    move_allowed = True
                    break
            if not move_allowed:
                continue
        make_move(&search.board, moves[index], &undo)
        if not is_in_check(&search.board, moving_color):
            unmake_move(&search.board, &undo)
            return moves[index]
        unmake_move(&search.board, &undo)
    return NO_MOVE


cdef object decode_move(int32_t move):
    if move < 0:
        return None
    return Move(move_from(move), move_to(move), move_piece(move))


cdef object decode_pv(Search* search, int ply):
    cdef int length = search.pv_len[ply]
    cdef int index
    values = []
    for index in range(length):
        values.append(decode_move(search.pv[ply][index]))
    return tuple(values)


def search_native(
    object position,
    int max_depth,
    object rule_history=None,
    object node_limit=None,
    object deadline=None,
    object stop_requested=None,
    object on_iteration=None,
    object nnue_model=None,
    object mate_policy="shortest",
    object profile_nnue=False,
    object transposition_table=None,
    object transposition_size_log=None,
    object natural_limit_enabled=True,
    object root_moves=None,
    object root_bound=None,
    object profile_root=False,
    object peer_transposition_tables=None,
    object publish_versions=False,
):
    cdef Search* search
    cdef NativeTranspositionTable table
    cdef NativeTranspositionTable peer_table
    cdef NativeRootBound root_bound_owner
    cdef int active_tt_log
    cdef int index
    cdef int ply
    cdef int depth
    cdef int64_t nodes_before
    cdef int32_t shortest_win = 0
    cdef int32_t fallback
    cdef int32_t best_move = NO_MOVE
    cdef int32_t score
    cdef int32_t previous_best = NO_MOVE
    cdef int32_t last_score
    cdef bint stopped = False
    cdef int completed_depth = 0
    cdef object pv
    cdef object last_variation = ()
    cdef object iterations = []
    cdef int root_move_index
    cdef int root_move_count
    cdef int peer_table_count = 0

    if mate_policy not in ("first", "shortest"):
        raise ValueError("unknown mate policy: {}".format(mate_policy))
    if transposition_table is None:
        table = NativeTranspositionTable()
    elif isinstance(transposition_table, NativeTranspositionTable):
        table = <NativeTranspositionTable>transposition_table
    else:
        raise TypeError(
            "transposition_table must be NativeTranspositionTable"
        )
    if transposition_size_log is None:
        active_tt_log = table.configured_size_log
    else:
        active_tt_log = int(transposition_size_log)
    if (
        active_tt_log < MIN_TT_SIZE_LOG
        or active_tt_log > table.configured_size_log
    ):
        raise ValueError(
            "active transposition size log must be between {} and {}".format(
                MIN_TT_SIZE_LOG,
                table.configured_size_log,
            )
        )
    table.advance_generation()
    search = <Search*>calloc(1, sizeof(Search))
    if search == NULL:
        raise MemoryError()
    search.tt_entries = table.entries
    search.tt_private_entries = table.private_entries
    search.tt_mask = (<uint32_t>1 << active_tt_log) - 1
    search.tt_generation = table.current_generation
    if publish_versions and not table.shared:
        free(search)
        raise ValueError(
            "publish_versions requires a shared transposition table"
        )
    search.tt_versioned = 1 if publish_versions else 0
    search.natural_limit_enabled = 1 if natural_limit_enabled else 0
    search.has_peer_table = False
    if peer_transposition_tables is not None:
        for peer_item in peer_transposition_tables:
            if peer_table_count >= MAX_PEER_TABLES:
                free(search)
                raise ValueError("too many peer transposition tables")
            if not isinstance(peer_item, NativeTranspositionTable):
                free(search)
                raise TypeError(
                    "peer_transposition_tables must contain "
                    "NativeTranspositionTable"
                )
            peer_table = <NativeTranspositionTable>peer_item
            if not peer_table.shared:
                free(search)
                raise ValueError(
                    "peer_transposition_tables must be shared"
                )
            search.peer_tt_entries[peer_table_count] = peer_table.entries
            search.peer_tt_masks[peer_table_count] = (
                (<uint32_t>1 << peer_table.configured_size_log) - 1
            )
            peer_table_count += 1
    search.peer_table_count = peer_table_count
    search.has_peer_table = peer_table_count > 0
    search.peer_tt_probes = 0
    search.peer_tt_key_matches = 0
    search.peer_tt_valid = 0
    search.peer_tt_moves = 0
    search.peer_tt_cutoffs = 0
    search.peer_tt_races = 0
    search.peer_fallback_valid = 0
    search.peer_fallback_cutoffs = 0
    search.root_bound = NULL
    search.root_bound_depth = max_depth
    search.root_improved = False
    if root_bound is not None:
        if not isinstance(root_bound, NativeRootBound):
            raise TypeError("root_bound must be NativeRootBound")
        root_bound_owner = <NativeRootBound>root_bound
        search.root_bound = &root_bound_owner.value
    search.root_move_count = 0
    if root_moves is not None:
        root_move_count = len(root_moves)
        if root_move_count < 1 or root_move_count > MAX_MOVES:
            raise ValueError("root_moves must contain between 1 and MAX_MOVES moves")
        for root_move_index in range(root_move_count):
            move = root_moves[root_move_index]
            search.root_moves[root_move_index] = encode_move(
                move.piece,
                move.from_square,
                move.to_square,
            )
        search.root_move_count = root_move_count

    try:
        initialize_board(&search.board, position)
        if nnue_model is not None:
            nnue_configure(&search.nnue, nnue_model)
            search.board.nnue = &search.nnue
            nnue_refresh(&search.nnue, &search.board)
            search.nnue.flips = 0
            search.nnue.refreshes = 0
        search.node_limit = <int64_t>node_limit if node_limit is not None else -1
        search.has_deadline = deadline is not None
        search.deadline = <double>deadline if deadline is not None else 0.0
        search.stop_callback = (
            <PyObject*>stop_requested
            if stop_requested is not None
            else NULL
        )
        search.perf_counter_func = (
            <PyObject*>_python_perf_counter
            if deadline is not None
            else NULL
        )
        search.callback_error = 0
        search.stopped = 0
        for index in range(PIECE_TYPE_COUNT * SQUARE_COUNT):
            search.history_scores[index] = 0
        for ply in range(MAX_PLY):
            search.killers[ply][0] = NO_MOVE
            search.killers[ply][1] = NO_MOVE
            search.pv_len[ply] = 0
            search.cycle_path[ply] = 0

        fallback = legal_fallback(search)
        if fallback == NO_MOVE:
            return (None, -MATE_SCORE, 0, 0, (), ())
        _initialize_rule_state(search, &search.board, rule_history)

        last_score = evaluate_board(&search.board)
        completed_depth = 0
        for depth in range(1, max_depth + 1):
            if search.stopped or search.overflow:
                break
            if (
                mate_policy == "shortest"
                and shortest_win > 0
                and depth >= shortest_win
            ):
                break
            if node_limit is not None and search.nodes >= search.node_limit:
                break
            if deadline is not None and _python_perf_counter() >= deadline:
                break
            if stop_requested is not None and stop_requested():
                break
            nodes_before = search.nodes
            with nogil:
                score = negamax(
                    search,
                    depth,
                    -INFINITY,
                    INFINITY,
                    0,
                    previous_best,
                    MAX_EXTENSIONS_PER_LINE,
                    -1,
                    NO_SQUARE,
                    False,
                )
            if search.callback_error:
                raise RuntimeError("native search stop callback failed")
            if search.stopped:
                stopped = True
                break
            if search.overflow:
                raise RuntimeError("native search exceeded its internal path limit")
            last_score = score
            pv = decode_pv(search, 0)
            if pv:
                previous_best = encode_move(
                    pv[0].piece,
                    pv[0].from_square,
                    pv[0].to_square,
                )
            last_variation = pv
            best_move = previous_best
            completed_depth = depth
            iterations.append(
                (
                    depth,
                    int(score),
                    int(search.nodes - nodes_before),
                    pv,
                )
            )
            if on_iteration is not None:
                on_iteration(
                    (
                        depth,
                        int(score),
                        int(search.nodes - nodes_before),
                        pv,
                    )
                )
            if mate_policy == "shortest":
                if abs(score) >= MATE_DISTANCE_THRESHOLD and score > 0:
                    shortest_win = MATE_SCORE - abs(score)
                else:
                    shortest_win = 0
            if abs(score) >= MATE_DISTANCE_THRESHOLD:
                if mate_policy == "first":
                    break
            if search.node_limit >= 0 and search.nodes >= search.node_limit:
                stopped = True
                break

        if completed_depth:
            pv = last_variation
        else:
            best_move = fallback
            pv = (decode_move(fallback),)
        if (
            search.root_bound != NULL
            and completed_depth > 0
            and completed_depth < max_depth
            and last_score >= MATE_DISTANCE_THRESHOLD
        ):
            if cc_bound_raise(search.root_bound, last_score):
                search.root_improved = True
        result = (
            decode_move(best_move),
            int(last_score),
            completed_depth,
            int(search.nodes),
            pv,
            tuple(iterations),
        )
        if profile_nnue:
            result += (
                {
                    "orientation_flips": int(search.nnue.flips),
                    "accumulator_refreshes": int(search.nnue.refreshes),
                    "transposition_size": int(search.tt_mask + 1),
                    "transposition_capacity": int(table.entry_count),
                    "transposition_generation": int(
                        table.current_generation
                    ),
                },
            )
        if profile_root:
            result += (
                {
                    "root_improved": bool(search.root_improved),
                    "root_bound": int(
                        cc_bound_load(search.root_bound)
                    )
                    if search.root_bound != NULL
                    else 0,
                    "peer_probes": int(search.peer_tt_probes),
                    "peer_key_matches": int(search.peer_tt_key_matches),
                    "peer_valid": int(search.peer_tt_valid),
                    "peer_moves": int(search.peer_tt_moves),
                    "peer_cutoffs": int(search.peer_tt_cutoffs),
                    "peer_races": int(search.peer_tt_races),
                    "peer_fallback_valid": int(
                        search.peer_fallback_valid
                    ),
                    "peer_fallback_cutoffs": int(
                        search.peer_fallback_cutoffs
                    ),
                },
            )
        return result
    finally:
        free(search.nnue.accumulators)
        free(search.nnue.hidden1)
        free(search.nnue.hidden2)
        free(search.nnue.relation_counts)
        free(search.nnue.relation_before_counts)
        free(search.nnue.relation_pieces)
        free(search.nnue.relation_before_squares)
        free(search.nnue.relation_after_squares)
        free(search.nnue.relation_projection)
        free(search)


def evaluate_native(object position, object nnue_model):
    cdef NNUEState* nnue = <NNUEState*>calloc(1, sizeof(NNUEState))
    cdef Board* board = <Board*>calloc(1, sizeof(Board))
    cdef float raw
    cdef double rounded
    if nnue == NULL or board == NULL:
        free(nnue)
        free(board)
        raise MemoryError()
    try:
        initialize_board(board, position)
        nnue_configure(nnue, nnue_model)
        nnue_refresh(nnue, board)
        raw = nnue_forward(nnue, board, board.side)
        rounded = nearbyint(<double>raw)
        if rounded > NNUE_SCORE_LIMIT:
            return NNUE_SCORE_LIMIT
        if rounded < -NNUE_SCORE_LIMIT:
            return -NNUE_SCORE_LIMIT
        return <int32_t>rounded
    finally:
        free(nnue.accumulators)
        free(nnue.hidden1)
        free(nnue.hidden2)
        free(nnue.relation_counts)
        free(nnue.relation_before_counts)
        free(nnue.relation_pieces)
        free(nnue.relation_before_squares)
        free(nnue.relation_after_squares)
        free(nnue.relation_projection)
        free(board)
        free(nnue)


_initialize_tables()
