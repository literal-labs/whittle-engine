# Whittle engine. `make` builds tg_cli and tg_server; `make ios` the iOS static library.

CC ?= clang
CFLAGS ?= -O2 -Wall -Wextra -Werror -std=c11 -fPIC

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
METAL_OBJ := whittle_engine_metal.o
# CoreGraphics: before macOS 14 a command-line tool gets no Metal device without it
METAL_LD := -framework Metal -framework Foundation -framework CoreGraphics
else
METAL_OBJ :=
METAL_LD :=
CFLAGS += -DWHITTLE_NO_METAL
# posix_memalign / clock_gettime need a POSIX feature-test macro on glibc
# (macOS declares them by default).
CFLAGS += -D_POSIX_C_SOURCE=200809L
endif

all: tg

# llama.cpp's flash attention (MIT), used by the ternary-grouped prefill, embedded as a string.
whittle_tg_fa_src.h: whittle_tg_fa.metal tools/tg_embed.py
	python3 tools/tg_embed.py whittle_tg_fa_src whittle_tg_fa.metal > $@

whittle_engine_metal.o: whittle_engine_metal.m whittle_engine_metal.h whittle_metal4.h whittle_tg_fa_src.h
	$(CC) -O2 -Wall -Wextra -Werror -fPIC -fobjc-arc -c -o $@ whittle_engine_metal.m

# whittle_bpe.c is a separate TU: it touches no weights and whittle_engine.c is long
# enough. whittle_unicode.h is generated — see tools/gen_unicode_tables.py.
BPE_SRC := whittle_bpe.c
BPE_HDR := whittle_bpe.h whittle_unicode.h


## iOS static library — the iOS app (ios/) links it.
IOS_SDK := $(shell xcrun --sdk iphoneos --show-sdk-path 2>/dev/null)
IOS_TARGET := arm64-apple-ios17.0
IOS_CFLAGS := -O2 -Wall -Wextra -Werror -fPIC -target $(IOS_TARGET) -isysroot $(IOS_SDK)

# WhittleBench links the image decoders too (tools/build_image_libs.sh builds the macOS and iOS ones)
ios: build/ios/libwhittle_engine.a build/deps/ios/lib/libjpeg.a

build/deps/ios/lib/libjpeg.a: tools/build_image_libs.sh
	tools/build_image_libs.sh

build/ios/libwhittle_engine.a: whittle_engine.c whittle_engine.h whittle_engine_metal.m whittle_engine_metal.h whittle_metal4.h whittle_tg_fa_src.h
	mkdir -p build/ios
	$(CC) $(IOS_CFLAGS) -std=c11 -c -o build/ios/whittle_engine.o whittle_engine.c
	$(CC) $(IOS_CFLAGS) -fobjc-arc -c -o build/ios/whittle_engine_metal.o whittle_engine_metal.m
	libtool -static -o $@ build/ios/whittle_engine.o build/ios/whittle_engine_metal.o

## macOS static library, for linking the engine into a Mac app.
MAC_TARGET := arm64-apple-macos14.0
MAC_CFLAGS := -O2 -Wall -Wextra -Werror -fPIC -target $(MAC_TARGET)

mac: build/mac/libwhittle_engine.a

build/mac/libwhittle_engine.a: whittle_engine.c whittle_engine.h whittle_engine_metal.m whittle_engine_metal.h whittle_metal4.h whittle_tg_fa_src.h
	mkdir -p build/mac
	$(CC) $(MAC_CFLAGS) -std=c11 -c -o build/mac/whittle_engine.o whittle_engine.c
	$(CC) $(MAC_CFLAGS) -fobjc-arc -c -o build/mac/whittle_engine_metal.o whittle_engine_metal.m
	libtool -static -o $@ build/mac/whittle_engine.o build/mac/whittle_engine_metal.o

## ---- tg: Whittle's ternary-grouped models ----
# whittle_gen.c is the sampler and MTP speculative decoding over whittle_engine.h;
# tg_server is the OpenAI-compatible server with the bundled chat UI.
GEN_SRC := whittle_gen.c

tg: tg_cli tg_server

# The chat UI in the browser, starting tg_server if it is not running (MODEL=path/to/model.whittlebin for
# another model; the default is in $WHITTLE_MODELS, ~/models/whittle).
demo: tg_server
	MODEL="$(MODEL)" ./tools/tg_demo_up.sh

tg_cli: tg_cli.c whittle_gen.h $(GEN_SRC) whittle_engine.c whittle_engine.h $(BPE_SRC) $(BPE_HDR) $(METAL_OBJ)
	$(CC) $(CFLAGS) -o $@ tg_cli.c $(GEN_SRC) whittle_engine.c $(BPE_SRC) $(METAL_OBJ) -lm $(METAL_LD)

# The bundled chat UI: one dependency-free HTML file served at / by tg_server.
tg_ui_src.h: tg_ui.html tools/tg_embed.py
	python3 tools/tg_embed.py tg_ui_src tg_ui.html > $@

# Images: the vision tower and the image processing (JPEG through libjpeg-turbo, PNG through libpng:
# tools/build_image_libs.sh).
JPEG_DIR := build/deps/mac
VISION_OBJ := whittle_vision.o whittle_image.o
VISION_LD := -L$(JPEG_DIR)/lib -ljpeg -lpng16 -lz -framework Accelerate -framework ImageIO -framework CoreGraphics

$(JPEG_DIR)/lib/libjpeg.a: tools/build_image_libs.sh
	tools/build_image_libs.sh

whittle_vision.o: whittle_vision.m whittle_vision.h whittle_image.h whittle_metal4.h
	$(CC) -O2 -Wall -Wextra -Werror -fPIC -fobjc-arc -c -o $@ whittle_vision.m

whittle_image.o: whittle_image.m whittle_image.h $(JPEG_DIR)/lib/libjpeg.a
	$(CC) -O2 -Wall -Wextra -Werror -fPIC -fobjc-arc -I$(JPEG_DIR)/include -c -o $@ whittle_image.m

tg_server: tg_server.c tg_tools.c tg_ui_src.h whittle_gen.h $(GEN_SRC) whittle_engine.c whittle_engine.h $(BPE_SRC) $(BPE_HDR) $(METAL_OBJ) $(VISION_OBJ)
	$(CC) $(CFLAGS) -D_DARWIN_C_SOURCE -o $@ tg_server.c $(GEN_SRC) whittle_engine.c $(BPE_SRC) $(METAL_OBJ) $(VISION_OBJ) -lm $(METAL_LD) $(VISION_LD) -lpthread

.PHONY: all clean demo tg ios mac
clean:
	rm -f whittle_engine_metal.o whittle_tg_fa_src.h $(VISION_OBJ)
	rm -f tg_cli tg_server tg_ui_src.h
	rm -rf build/ios build/mac




