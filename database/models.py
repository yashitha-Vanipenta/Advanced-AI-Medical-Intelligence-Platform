from database.database import (
    create_table,
    save_prediction,
    get_history
)

create_table()

def add_prediction(image_name, prediction, confidence, report):
    save_prediction(image_name, prediction, confidence, report)

def get_predictions():
    return get_history()