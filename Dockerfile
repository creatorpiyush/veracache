# syntax=docker/dockerfile:1
FROM docker.io/library/rust:1-trixie AS build
WORKDIR /src
COPY . .
RUN cargo build --release --locked --package veracache-cli \
    && install -D target/release/veracache /out/veracache \
    && mkdir -p /out/data

# distroless/cc adds glibc and libstdc++, which ONNX Runtime needs.
FROM gcr.io/distroless/cc-debian13:nonroot
COPY --from=build /out/veracache /usr/local/bin/veracache
# The embedding model and the SQLite database go in a volume here.
COPY --from=build --chown=nonroot:nonroot /out/data /data
WORKDIR /data
ENV VERACACHE_LISTEN=0.0.0.0:8080
EXPOSE 8080
ENTRYPOINT ["veracache"]
CMD ["serve"]
