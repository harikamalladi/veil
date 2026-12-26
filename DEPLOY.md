# Putting Veil online

Two free accounts are needed. You create them and type the keys yourself.
**GitHub** stores the code and the model file. **Vercel** runs Veil from it.

## 1. GitHub
1. Sign up at https://github.com.
2. Create an empty **public** repository called `veil` (no README, no licence file), then upload the code:
   `git remote add origin https://github.com/YOUR-NAME/veil.git` and `git push -u origin main`.
   Commits show the email they were made with. To hide it, use the private address from Settings > Emails first.
3. Releases > Create a new release, tag `model-v1`. Attach these two files from `models/onnx/blocks-int8/`:
   `model.ort` and `tokenizer.json`. Publish.
4. `models/model.json` holds the release's address, in `url`. In your own copy, put your own name in it.

## 2. Vercel
1. Sign up at https://vercel.com with **Continue with GitHub**, on the free Hobby plan.
2. Add New > Project, and import `veil`.
3. Before pressing Deploy, open **Environment Variables** and add:

   | Name | Value |
   |---|---|
   | `GEMINI_API_KEY` | your Gemini key |
   | `VEIL_ACCESS_KEY` | a long random password; `openssl rand -hex 24` makes one |
   | `VEIL_DEMO_REPLIES` | `50` |
   | `VERCEL_SUPPORT_LARGE_FUNCTIONS` | `1` |

   The last one is needed because Veil is about 363 MB. Vercel's 500 MB limit for Python only applies when Vercel
   chooses the install command itself; with ours the limit is 225 MB unless this option (a beta) is on.
4. Press **Deploy**. The first build takes a few minutes.

## 3. Check
- The page opens, the examples work, and a made-up message comes back with its details restored.
- `https://YOUR-ADDRESS/health` says `ok`.
- In Google AI Studio, billing is **off** for the key, so using up the quota can never cost money.

If something is wrong: Vercel > the project > Deployments > the latest one > Build Logs, or Logs for a running copy.
