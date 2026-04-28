FROM python:3.10

WORKDIR /wireless-data-lake

# Copy the Jupyter Notebook file into the container
COPY canonical/ /wireless-data-lake/canonical/
COPY registry/ /wireless-data-lake/registry/
COPY add_data.sh /wireless-data-lake
COPY *.py /wireless-data-lake
COPY *.zip /wireless-data-lake
COPY requirements.txt /wireless-data-lake

# Install Jupyter Notebook and scikit-learn
RUN pip install -r requirements.txt
RUN pip install jupyter jupyterlab jupyterlab_widgets ipywidgets

