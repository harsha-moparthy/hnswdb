GO ?= go

.PHONY: build test race bench-sift plots serve clean

build:
	$(GO) build ./...

test:
	$(GO) test ./... -count=1

race:
	$(GO) test ./... -race -count=1

# Download SIFT1M into data/ (~500 MB unpacked).
data/sift/sift_base.fvecs:
	mkdir -p data
	curl -L -o data/sift.tar.gz ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
	tar xzf data/sift.tar.gz -C data && rm data/sift.tar.gz

bench-sift: data/sift/sift_base.fvecs
	$(GO) run ./cmd/bench recall -base data/sift/sift_base.fvecs \
		-query data/sift/sift_query.fvecs -gt data/sift/sift_groundtruth.ivecs \
		-nq 1000 -grid "8:200,16:200,32:200,16:100" -out bench/results/recall_sift1m.csv
	$(GO) run ./cmd/bench filter -base data/sift/sift_base.fvecs \
		-query data/sift/sift_query.fvecs -nq 200 -out bench/results/filter_sift1m.csv
	$(GO) run ./cmd/bench delete -base data/sift/sift_base.fvecs \
		-query data/sift/sift_query.fvecs -nq 500 -out bench/results/delete_sift1m.csv

plots:
	python3 scripts/plot.py

serve:
	$(GO) run ./cmd/hnswdb -addr :6333

clean:
	rm -rf bench/cache
