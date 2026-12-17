UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
  ifeq ($(origin CC),default)
    HOMEBREW_GCC := $(shell for g in /opt/homebrew/opt/gcc/bin/gcc-[0-9]* /usr/local/opt/gcc/bin/gcc-[0-9]*; do [ -x "$$g" ] && echo "$$g"; done | sort -V | tail -n 1)
    ifneq ($(HOMEBREW_GCC),)
      CC := $(HOMEBREW_GCC)
    else
      CC := gcc
    endif
  endif
  OPENBLAS_PREFIX ?= $(shell [ -d /opt/homebrew/opt/openblas ] && echo /opt/homebrew/opt/openblas || echo /usr/local/opt/openblas)
  CFLAGS_ARCH := -std=c99 -O2 -fopenmp -frounding-math -ffp-contract=off -fno-fast-math -fno-associative-math -fno-reciprocal-math -fPIC -Wall -Wextra -I$(OPENBLAS_PREFIX)/include
  CFLAGS_FMA_MUT := -std=c99 -O2 -fopenmp -ffp-contract=fast -fPIC -Wall -Wextra -I$(OPENBLAS_PREFIX)/include -DMUTANT_FMA_INJECT
  LDFLAGS := -shared -L$(OPENBLAS_PREFIX)/lib -Wl,-rpath,$(OPENBLAS_PREFIX)/lib -lopenblas -lm -fopenmp
  OBJDUMP ?= objdump
else
  ifeq ($(origin CC),default)
    CC := gcc
  endif
  CFLAGS_ARCH := -std=c99 -O2 -fopenmp -frounding-math -ffp-contract=off -mno-fma -fno-fast-math -fno-associative-math -fno-reciprocal-math -fPIC -Wall -Wextra
  CFLAGS_FMA_MUT := -std=c99 -O2 -fopenmp -mfma -ffp-contract=fast -fPIC -Wall -Wextra -DMUTANT_FMA_INJECT
  LDFLAGS := -shared -lopenblas -lm -fopenmp
  OBJDUMP ?= objdump
endif

all: build/librump_blas_cap.so build/librump_blas_cap_mut_ro.so build/librump_blas_cap_mut_env.so build/librump_blas_cap_mut_fma.so

build:
	mkdir -p build

build/librump_blas_cap.so: src/rump_blas_cap.c src/rump_blas_cap.h | build
	$(CC) $(CFLAGS_ARCH) src/rump_blas_cap.c -o $@ $(LDFLAGS)

build/librump_blas_cap_mut_ro.so: src/rump_blas_cap.c src/rump_blas_cap.h | build
	$(CC) $(CFLAGS_ARCH) -DMUTANT_ROUNDING_ONLY src/rump_blas_cap.c -o $@ $(LDFLAGS)

build/librump_blas_cap_mut_env.so: src/rump_blas_cap.c src/rump_blas_cap.h | build
	$(CC) $(CFLAGS_ARCH) -DMUTANT_ENVELOPE_SIGN src/rump_blas_cap.c -o $@ $(LDFLAGS)

build/librump_blas_cap_mut_fma.so: src/rump_blas_cap.c src/rump_blas_cap.h | build
	$(CC) $(CFLAGS_FMA_MUT) src/rump_blas_cap.c -o $@ $(LDFLAGS)

clean:
	rm -rf build/*.so
