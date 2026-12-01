PYTHON ?= uv run --frozen python
OUT ?= reproduced
WORKERS ?= 8

.DEFAULT_GOAL := reproduce
.PHONY: reproduce replay-chains clean

reproduce:
	rm -rf $(OUT) && mkdir -p $(OUT)
	$(PYTHON) -m experiments.replays.enumerate_finite_model_schedules --output $(OUT)/finite-model-schedules.json
	$(PYTHON) -m experiments.reproduce --output $(OUT)/paper_numbers.json \
	  --finite-model $(OUT)/finite-model-schedules.json --expected artifacts/paper_numbers.json
	@for model in qwen35 granite42; do \
	  $(PYTHON) -m experiments.replays.physical_reexecution \
	    --matrix artifacts/results/complete-table-round04-$$model.json \
	    --record artifacts/results/round04-$$model-physical-reexecution-20261002.json \
	    --output $(OUT)/round04-$$model-physical-reexecution-20261002.json && \
	  cmp artifacts/results/round04-$$model-physical-reexecution-20261002.json \
	    $(OUT)/round04-$$model-physical-reexecution-20261002.json || exit $$?; \
	  echo "match physical reexecution $$model"; \
	done

replay-chains:
	mkdir -p $(OUT)
	$(PYTHON) -m experiments.replays.sigma_history chains --output $(OUT)/sigma-chain-history.json \
	  --paired-output $(OUT)/sigma-chain-history-paired.json --workers $(WORKERS)
	$(PYTHON) -m experiments.compare_records artifacts/results/sigma-chain-history.json $(OUT)/sigma-chain-history.json
	$(PYTHON) -m experiments.compare_records artifacts/results/sigma-chain-history-paired.json \
	  $(OUT)/sigma-chain-history-paired.json

clean:
	rm -rf $(OUT)
