FROM python:3.11-slim

# Match the numerical stack used to sample the training release.
RUN --mount=type=bind,target=/src,rw \
    python -m pip install --no-cache-dir /src numpy==1.26.4 scipy==1.15.3

ENV WORLDLEAGUE_GENERATOR_DATA=/opt/worldleague/generator-data
COPY --from=generator-data /released/ /opt/worldleague/generator-data/released/
COPY --from=generator-data /inventory/ /opt/worldleague/generator-data/inventory/

WORKDIR /outputs
ENTRYPOINT ["worldleague"]
CMD ["generate", "--help"]
