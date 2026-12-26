# Putting Veil online

Two free accounts are needed. You create them and type the keys yourself.
**GitHub** stores the code and the model file. **Vercel** runs Veil from it.

## 1. GitHub
1. Sign up at https://github.com.
2. Settings > Emails: tick **Keep my email addresses private** and **Block command line pushes that expose my email**.
   The page then shows a private address such as `12345678+name@users.noreply.github.com`.
3. Before the first upload, replace the email in the project's history with that address.
4. Create an empty **public** repository called `veil` (no README, no licence file), then upload the code.
5. Releases > Create a new release, tag `model-v1`. Attach these two files from `models/onnx/blocks-int8/`:
   `model.ort` and `tokenizer.json`. Publish.
6. Put the release's address in `models/model.json`, in `url`:
   `https://github.com/YOUR-NAME/veil/releases/download/model-v1`. Commit and upload.

## 2. Vercel
1. Sign up at https://vercel.com with **Continue with GitHub**, on the free Hobby plan.
2. Add New > Project, and import `veil`.
3. Before pressing Deploy, open **Environment Variables** and add:

   | Name | Value |
   |---|---|
   | `GEMINI_API_KEY` | your Gemini key |
   | `VEIL_ACCESS_KEY` | a long random password; `openssl rand -hex 24` makes one |
   | `VEIL_DEMO_REPLIES` | `50` |
4. Press **Deploy**. The first build takes a few minutes.

## 3. Check
- The page opens, the examples work, and a made-up message comes back with its details restored.
- `https://YOUR-ADDRESS/health` says `ok`.
- In Google AI Studio, billing is **off** for the key, so using up the quota can never cost money.

If something is wrong: Vercel > the project > Deployments > the latest one > Build Logs, or Logs for a running copy.
