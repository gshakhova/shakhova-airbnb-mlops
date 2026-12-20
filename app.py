'''FastAPI-сервис для предсказания цены Airbnb-объявления'''

import pickle

from contextlib import asynccontextmanager
from datetime import date
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from airbnb_common import MODEL_PATH, MODEL_VERSION, raw_feature_columns, to_frame

@asynccontextmanager

async def lifespan(app: FastAPI):

    # загружаем обученный Pipeline
    with MODEL_PATH.open('rb') as file:

        app.state.model = pickle.load(file)

    yield

app = FastAPI(title='Airbnb London Price API', lifespan=lifespan)

class ListingInput(BaseModel):

    model_config = ConfigDict(extra='forbid',
                              json_schema_extra={'example': {'latitude': 51.5111,
                                                             'longitude': -0.19825,
                                                             'accommodates': 2,
                                                             'bathrooms': 1.0,
                                                             'bedrooms': 1.0,
                                                             'beds': 1.0,
                                                             'minimum_nights': 4,
                                                             'snapshot_date': '2026-09-17',
                                                             'neighbourhood_cleansed': 'Kensington and Chelsea',
                                                             'property_type': 'Entire rental unit',
                                                             'room_type': 'Entire home/apt'}})

    latitude: float = Field(ge=51.0, le=52.0)
    longitude: float = Field(ge=-1.0, le=1.0)
    accommodates: int = Field(ge=1)
    bathrooms: Optional[float] = Field(default=None, ge=0)
    bedrooms: Optional[float] = Field(default=None, ge=0)
    beds: Optional[float] = Field(default=None, ge=0)
    minimum_nights: Optional[float] = Field(default=None, ge=1)
    snapshot_date: date
    neighbourhood_cleansed: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)

class PredictionOutput(BaseModel):

    price: float
    model_version: str

@app.get('/health')

def health():

    return {'status': 'ok', 'model_loaded': hasattr(app.state, 'model')}

@app.get('/model')

def model_info():

    return {'version': MODEL_VERSION,
            'model_path': str(MODEL_PATH),
            'features': raw_feature_columns}

@app.post('/predict', response_model=PredictionOutput)

def predict(data: ListingInput):

    try:

        prediction = app.state.model.predict(to_frame([data.model_dump(mode='json')]))

    except Exception as err:

        raise HTTPException(status_code=422, detail=f'Prediction failed: {err}') from err

    return {'price': round(float(prediction[0]), 2), 'model_version': MODEL_VERSION}