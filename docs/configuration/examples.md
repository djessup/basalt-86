# Example configurations

Start with `bin/basalt serve --config basalt_config.json`. Model paths are relative to the file. Settings: [configuration](index.md).

## One GPU (32 GB) and RAM

```json
{
  "version": 2,
  "models": [{ "model": "model.basalt", "gpu": "0", "max-context": 262144, "kv": "int8" }],
  "engine": { "resident-experts": true, "vram-reserve-mib": 700 },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

## A GPU and a smaller second card (peer expert tier)

Like the first, with `"gpu": "0,1"`, `"gpu-mode": "peer"` and `"vision": 1`, which runs the image encoder on the second card too.

## Inkling 2 Mini on one card

The whole model sits on the card; the context takes what the weights leave ([guide](../models/inkling2.md#memory)).

```json
{
  "version": 2,
  "models": [{ "model": "Inkling-2-Mini-NVFP4-MX8.basalt", "gpu": "0", "max-context": 262144, "vision": "dynamic" }],
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

## A low-VRAM card

Like the first, with `"max-context": 65536`, `"kv": "nvfp4"` and `"vram-reserve-mib": 1024`.

Several models: [models and the router](models.md). `"relaxed-drafting": 0.5` in an entry trades exactness under sampling for speed
([precision](../precision/qwen38-flash-next.md#relaxed-drafting)).

## JSONC comments and trailing commas

`basalt serve --config FILE` accepts ordinary JSON and this JSONC subset: `//` line comments, `/* ... */` block comments,
and a trailing comma after the last item in an object or array. Strings still use JSON double quotes and escapes; comment
markers and commas inside strings are kept as written. Single quotes, unquoted keys and other JSON5 syntax are not supported.

```jsonc
{
  "version": 2,
  "models": [
    {
      "model": "./model.basalt",
      // In peer mode the first GPU is primary.
      "gpu": "0,1",
      "gpu-mode": "peer",
    },
  ],
  "engine": {
    /* Leave enough RAM for the OS and other apps. */
    "ram-reserve-mib": 12288,
  },
}
```

Use `.jsonc` as the extension for these files. The Windows wizard lists `*.profile.jsonc` files placed in its
`.basalt-wizard` directory; select **Load** to review or edit one. Existing `.json` profiles remain supported, and files
saved by the wizard remain strict JSON. Relative model paths resolve from the profile file's directory.
