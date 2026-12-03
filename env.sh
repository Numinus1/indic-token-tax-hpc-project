# env.sh — run `source env.sh` from the project root at the start of each work session
export HPC_ROOT="${HPC_ROOT:-$PWD}"
export CXX=/opt/homebrew/opt/llvm/bin/clang++   # Homebrew clang (has OpenMP)
export OMPI_CXX="$CXX"                          # make mpicxx use it too
# Link against Homebrew's libc++/libunwind (matching its headers), and find them at run time
LLVM_LIB=/opt/homebrew/opt/llvm/lib
export LDFLAGS="-L$LLVM_LIB/c++ -L$LLVM_LIB/unwind -lunwind -Wl,-rpath,$LLVM_LIB/c++ -Wl,-rpath,$LLVM_LIB/unwind"
source "$HPC_ROOT/venv/bin/activate"            # Python env for harness + downloads
