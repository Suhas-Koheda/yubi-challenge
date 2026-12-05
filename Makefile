# Yubi Voice-Agent Safety & Invariant Verification
SHELL := /bin/sh
PYTHON ?= python3
PKG := yubi_voice_safety
export PYTHONPATH := $(CURDIR)/src

.PHONY: run test benchmark check-policy docker clean lint

# One-command end-to-end run on sample evaluation data.
run:
	$(PYTHON) -m $(PKG) audit examples/sample_calls.jsonl --policy examples/policy.json --format text

# One-command run WITHOUT a custom policy (built-in safe defaults).
run-default:
	$(PYTHON) -m $(PKG) audit examples/sample_calls.jsonl --format text

test:
	$(PYTHON) -m unittest discover -s tests -v

benchmark:
	$(PYTHON) -m $(PKG) benchmark --n 100000

check-policy:
	$(PYTHON) -m $(PKG) check-policy examples/policy.json

docker:
	docker build -t yubi-voice-safety .
	docker run --rm yubi-voice-safety

clean:
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
	rm -rf build dist *.egg-info
