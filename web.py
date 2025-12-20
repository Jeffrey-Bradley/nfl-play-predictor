from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import pandas

from predict import predict_play, get_possible_coaches
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PlayRequest(BaseModel):
    posteam: str
    game_half: str
    defteam: str
    home_coach: str
    away_coach: str
    yardline_100: float
    quarter_seconds_remaining: float
    half_seconds_remaining: float
    game_seconds_remaining: float
    ydstogo: float
    drive: int
    down: int
    qtr: int
    posteam_score: int
    defteam_score: int
    week: int


@app.get("/")
def read_root():
    return {"message": "NFL Play Predictor API"}

@app.get("/coaches")
def get_coaches():
    try:
        return get_possible_coaches()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving coaches: {e}")

@app.post("/predict")
def predict_endpoint(payload: PlayRequest):
    try:
        data = payload.dict()
        # Call the existing prediction function
        prediction, probs = predict_play(
            data['posteam'], data['game_half'], data['defteam'],
            data['home_coach'], data['away_coach'], data['yardline_100'],
            data['quarter_seconds_remaining'], data['half_seconds_remaining'],
            data['game_seconds_remaining'], data['ydstogo'], data['drive'],
            data['down'], data['posteam_score'], data['defteam_score'],
            data['week'], data['qtr']
        )

        return {"prediction": prediction, "probabilities": probs}

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")