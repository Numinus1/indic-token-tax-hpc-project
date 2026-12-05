# On macOS, `source env.sh` (from the project root) first so $CXX is Homebrew clang (has OpenMP).
CXX      ?= c++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra
OMPFLAGS ?= -fopenmp
MPICXX   ?= mpicxx
BINS = count_words count_words_par count_words_par2 count_words_mpi count_chunks train train_xw encode encode_xw count_words_flat train_flat

all: $(BINS)

count_words: count_words.cpp pretok.hpp io.hpp
	$(CXX) $(CXXFLAGS) -o $@ count_words.cpp $(LDFLAGS)

count_words_par: count_words_par.cpp pretok.hpp io.hpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -o $@ count_words_par.cpp $(LDFLAGS)

count_words_par2: count_words_par2.cpp pretok.hpp io.hpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -o $@ count_words_par2.cpp $(LDFLAGS)

count_words_mpi: count_words_mpi.cpp pretok.hpp io.hpp
	$(MPICXX) $(CXXFLAGS) -o $@ count_words_mpi.cpp $(LDFLAGS)

count_chunks: count_chunks.cpp chunk.hpp pretok.hpp io.hpp
	$(CXX) $(CXXFLAGS) -o $@ count_chunks.cpp $(LDFLAGS)

train: train.cpp bpe_train.hpp bpe_core.hpp pretok.hpp io.hpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -o $@ train.cpp $(LDFLAGS)

train_xw: train_xw.cpp bpe_train.hpp tokenizer.hpp bpe_core.hpp pretok.hpp io.hpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -o $@ train_xw.cpp $(LDFLAGS)

encode: encode.cpp tokenizer.hpp bpe_core.hpp pretok.hpp io.hpp
	$(CXX) $(CXXFLAGS) -o $@ encode.cpp $(LDFLAGS)

encode_xw: encode_xw.cpp tokenizer.hpp chunk.hpp bpe_core.hpp pretok.hpp io.hpp
	$(CXX) $(CXXFLAGS) -o $@ encode_xw.cpp $(LDFLAGS)

count_words_flat: count_words_flat.cpp flat_map.hpp pretok.hpp io.hpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -o $@ count_words_flat.cpp $(LDFLAGS)

train_flat: train_flat.cpp bpe_train_t.hpp bpe_train.hpp flat_map.hpp bpe_core.hpp pretok.hpp io.hpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -o $@ train_flat.cpp $(LDFLAGS)

clean:
	rm -f $(BINS)
.PHONY: all clean
