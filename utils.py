#############################################################################################################
# DATABASE UTILS
#############################################################################################################

# EXTERNAL
import sys
import os
import logging
import numpy as np
import pandas as pd
import datetime
import psycopg2
import skimage
import georeader

# MARSML
from marsml import processor
from marsml import db_events
from marsml import mars_location_images
from marsml.utils import CustomConfigParser, fs_access_from_config, setup_stream_logger
from marsml import mars_location_images
from marsml.mars_sentinel2 import s2l89_processor

#############################################################################################################
# SETUP
#############################################################################################################

DEFAULT_TMP = '/mnt/imeodata/tmp_mm/'

def _set_up(tmp = DEFAULT_TMP):
    ''' Function to set up all simulations
    '''
    # Set-up a logger
    logger = logging.getLogger(__name__)
    # Read the configuration file
    config = CustomConfigParser()
    config.read("/home/azureuser/OPERATIONAL/marsml/config/configuration.cfg")
    # Initialize logger and connection to the database
    ev = db_events.db_events(config, logger=logger)
    fs = fs_access_from_config(config)
    # All-satellite processor
    proc_multi = s2l89_processor.S2L89Processor(logger=logger, db_events=ev, fs=fs)
    proc_hyper = processor.SatProcessor(db_events=ev, fs=fs, logger=logger, tempfolder = tmp)
    # Return the set up
    return {
        'logger':logger,
        'config':config,
        'ev': ev,
        'proc_multi':proc_multi,
        'proc':proc_hyper,
    }

#############################################################################################################
# DATABASE SETUP
#############################################################################################################

def _db_setup():
    '''
    '''
    # stablish connection with the dataset
    mydb = psycopg2.connect(
      host="economydiv04.postgres.database.azure.com",
      port = 5432,
      database="imeo_data_acc",
      user="imeo_acc",
      password="ylXlrT39BSn9to4kd"
    )
    # return the connection to the db
    return mydb

#############################################################################################################
#  MLI Loading 
#############################################################################################################

def prepare_mli(setup, id_loc_image):
    ''' Loads mli info.
    '''
    # Load the mli
    mli = mars_location_images.MarsLocationImage.from_id_loc_image(
        setup['ev'], id_loc_image)
    # Load the ch4 and plumemask
    setup['proc'].load_image(mli)
    setup['proc'].load_ch4(mli)
    setup['proc'].load_plumemask(mli)
    # Return the mli
    return mli

def prepare_prediction(plume_geometry, geotensor):
    ''' Plume geometry as a geotensor
    '''
    # Prediction of the plume
    prediction_raster = georeader.rasterize.rasterize_geometry_like(
        plume_geometry, 
        geotensor,
        crs_geometry='EPSG:4326')
    # Return the plume
    return prediction_raster

#############################################################################################################
#  PLUME Loading 
#############################################################################################################

def prepare_prediction(plume_geometry, geotensor):
    ''' Plume geometry as a geotensor
    '''
    # Prediction of the plume
    prediction_raster = georeader.rasterize.rasterize_geometry_like(
        plume_geometry, 
        geotensor,
        crs_geometry='EPSG:4326')
    # Return the plume
    return prediction_raster

#############################################################################################################
# OVERLAPS
#############################################################################################################

def _szymkiewicz_simpson_coef(mask_true, mask_hat):
    return np.sum(mask_true * mask_hat) / np.min((np.sum(mask_true), np.sum(mask_hat)))

def _analyse_overlap(mask_true, mask_hat):
    ''' Intersection over the minimum area
    :param mask_true: array. Ground truth mask.
    :param mask_hat: array. Predicted mask.
    :returns: tuple. Selected object, ovarlap arrea %
    '''
    # Initialize output
    best_object = mask_hat; best_overlap = 0
    # Labelling all the objects in the prediction
    labels, nlabel = skimage.measure.label(mask_hat, return_num = True)
    # If there is anything more than the background
    if nlabel > 0:
        # 3D array with masks for independent objects (range does not include the end)
        objects = np.array([labels == i for i in range(1, nlabel + 1)])
        # Overlap between ground-truth and the objects
        overlaps = [_szymkiewicz_simpson_coef(mask_true, objects[i]) for i in range(nlabel)]
        # If there is any object with an overlap
        if len(overlaps) > 0:
            # Select the one with maximum overlap
            selected = np.argmax(overlaps)
            # Replace the overlap value
            best_overlap = overlaps[selected] * 100
            # Replace the object with maximum overlap
            best_object = objects[selected]
    # Return the values
    return best_object, best_overlap