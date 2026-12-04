# Your guide

## Learn it in order
Run one notebook stage at a time. Move on when you can answer:
1. What is one row of the data? Why is it not a rain-gauge reading?
2. Why is a missing day not the same as a dry day?
3. What makes a year "unusual" here?
4. What is data leakage, and how do the lag features avoid it?
5. Why split by time? Why have a baseline?
6. Did any model beat the baseline, and by enough to matter?

## Try these experiments
- Enter your village's coordinates. Confirm them on a map first.
- Change the false-start thresholds. Do the flagged years match what your family remembers?

## Put it on GitHub
Create an empty repository called `gambia-rainfall` on github.com (no README), then in the project folder:
```
git init
git add .
git commit -m "Add Gambian rainfall analysis project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/gambia-rainfall.git
git push -u origin main
```

## Deploy
On share.streamlit.io, sign in with GitHub, create an app, pick the repository, branch `main`,
file `app.py`, and deploy.

## On your CV (after you have run it and understand it)
**Gambian Rainfall Analysis** (Python, Pandas, scikit-learn, Streamlit)
- Analysed daily NASA POWER rainfall estimates to study seasonal patterns and dry spells after first rains.
- Compared regression models with a monthly-average baseline using a time-based split.
- Built an interactive Streamlit dashboard.

Add a result only from your own run, and say "deployed" only once it is. Be ready to say that you
built it with AI assistance and to explain every step.
