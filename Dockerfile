FROM python:3.14-slim@sha256:22eafb370920ad8b429e0aec3fff433e0669968519f5d60469d83729c138b28b
RUN apt-get update && apt-get install -y --no-install-recommends g++ make cmake libssl-dev libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /harness
COPY requirements-lock.txt .
RUN python -m pip install --no-cache-dir -r requirements-lock.txt
COPY sim sim
COPY vector_cache_harness vector_cache_harness
COPY tests tests
RUN cmake -S sim -B build -DCMAKE_BUILD_TYPE=Release -DH1_ENABLE_LRU_TESTS=ON && cmake --build build -j 2
CMD ["sh", "-c", "ctest --test-dir build --output-on-failure && python -m pytest -q -p no:cacheprovider"]
