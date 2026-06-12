# Deployment Guide

## Option A: GitHub + Streamlit Community Cloud

1. Create a new GitHub repository, for example:

   `delivery-dispatch-optimization`

2. Push this folder:

   ```bash
   git init
   git add .
   git commit -m "Initial public demo"
   git branch -M main
   git remote add origin https://github.com/<your-user>/delivery-dispatch-optimization.git
   git push -u origin main
   ```

3. Open Streamlit Community Cloud:

   `https://share.streamlit.io/`

4. Choose:

   - Repository: `delivery-dispatch-optimization`
   - Branch: `main`
   - Main file path: `app.py`

5. After deployment, use the Streamlit app URL as the project link in job applications.

## Option B: GitHub README Only

If there is no time to deploy a live app, use the GitHub repository URL directly. Make sure the README includes:

- problem framing
- model task definition
- feature engineering
- validation metrics
- privacy note
- screenshots or demo GIF if available

## Recommended Application Link

For product/data roles, prefer the live Streamlit demo URL because it communicates product thinking faster. Put the GitHub link inside the demo sidebar or README for technical reviewers.
