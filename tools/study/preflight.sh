#!/bin/bash
# No GPU task may run while a calibration/test starts. Stops stale mural
# containers, keeping only the long-lived idle shell.
IDLE=d18ddeb91f6e
for c in $(sg docker -c 'docker ps -q --filter ancestor=mural:jp72-orin'); do
  if [ "$c" != "$IDLE" ]; then
    echo "stopping stale container $c"
    sg docker -c "docker kill $c" >/dev/null
  fi
done
left=$(sg docker -c 'docker ps -q --filter ancestor=mural:jp72-orin' | grep -v "$IDLE" | wc -l)
echo "GPU preflight: $left active mural containers (0 = clean)"
