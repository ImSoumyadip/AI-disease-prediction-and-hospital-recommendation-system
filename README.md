To run the files altogether, first create a virtual environment 
Then install the requirements.txt contents
Then Install mongodb and create a local database server
Activate the virtual environment
Run python seed_hospitals.py ----> to load the database 
Run python -m uvicorn main:app --reload  ------> to run the app
add /docs at the end of URL to get all the docs version of endpoints to try out every endpoint 
