import pandas as pd
from pymongo import GEOSPHERE, ASCENDING
from database import hospitals_collection


def clean_val(val):
    if pd.isna(val):
        return None
    s = str(val).strip()
    if s in ("", "0", "0.0", "NA", "N/A", "nan", "None"):
        return None
    return s.replace("\\n", " ").replace("\n", " ")


def parse_geo_point(coord_str):
    if pd.isna(coord_str):
        return None
    parts = [p.strip() for p in str(coord_str).split(",")]
    if len(parts) != 2:
        return None
    try:
        lat, lon = float(parts[0]), float(parts[1])
        if -90 <= lat <= 90 and -180 <= lon <= 180 and not (lat == 0 and lon == 0):
            # MongoDB GeoJSON requires [longitude, latitude]
            return {"type": "Point", "coordinates": [lon, lat]}
    except ValueError:
        return None
    return None


def seed():
    df = pd.read_csv("hospital_directory.csv", low_memory=False)
    docs = []
    geo_count = 0

    for _, row in df.iterrows():
        doc = {
            "sr_no": int(row["Sr_No"]) if pd.notna(row["Sr_No"]) else None,
            "name": clean_val(row["Hospital_Name"]),
            "category": clean_val(row["Hospital_Category"]),
            "care_type": clean_val(row["Hospital_Care_Type"]),
            "medicine_system": clean_val(row["Discipline_Systems_of_Medicine"]),
            "address": clean_val(row["Address_Original_First_Line"]),
            "location": clean_val(row["Location"]),
            "state": clean_val(row["State"]),
            "district": clean_val(row["District"]),
            "pincode": clean_val(row["Pincode"]),
            "telephone": clean_val(row["Telephone"]),
            "mobile": clean_val(row["Mobile_Number"]),
            "emergency_num": clean_val(row["Emergency_Num"]),
            "ambulance_num": clean_val(row["Ambulance_Phone_No"]),
            "specialties": clean_val(row["Specialties"]),
            "facilities": clean_val(row["Facilities"]),
            "emergency_services": clean_val(row["Emergency_Services"]),
            "total_beds": clean_val(row["Total_Num_Beds"]),
            "website": clean_val(row["Website"]),
        }

        # Only add geo_location when coordinates are valid (required for 2dsphere index)
        geo_point = parse_geo_point(row["Location_Coordinates"])
        if geo_point:
            doc["geo_location"] = geo_point
            geo_count += 1

        docs.append(doc)

    # Reset collection to avoid duplicate seeds
    hospitals_collection.drop()
    hospitals_collection.insert_many(docs)

    # Create geospatial and text-lookup indexes
    hospitals_collection.create_index([("geo_location", GEOSPHERE)])
    hospitals_collection.create_index([("district", ASCENDING), ("pincode", ASCENDING)])

    print(f"Inserted {len(docs)} hospitals ({geo_count} with valid GPS coordinates).")


if __name__ == "__main__":
    seed()