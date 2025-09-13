from typing import List
from pydantic import BaseModel, Field


class Experience(BaseModel):
    title: str = Field(..., alias="Title")
    location: str = Field(..., alias="Location")
    tenure: str = Field(..., alias="Tenure Dates of the experience")
    company: str = Field(..., alias="Company")


class AllExperiences(BaseModel):
    experiences: List[Experience] = Field(..., alias="Experiences")
