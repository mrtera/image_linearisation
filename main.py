#%%
import os
import gc
import glob
from timeit import default_timer as timer  
from time import time 
from tkinter import *
from tkinter.ttk import *
from tkinter import filedialog
try:
    import tifffile as tiff
    import numpy as np
    from numba import jit, prange
except ImportError:
    print('tifffile, numpy or numba import error, please install with: \n pip install tifffile numpy numba')
    

from HMF import *
# from remapping import *
from sine_scan_correction import remapping2D, remapping3D

try:
    import rawdata
    import imaging
    import napari_streamin.arrays
    from napari_streamin.read_ird import create_metadata
except ImportError:
    print('napari_streamin import error, can only process tif files')


def timer_func(func): 
    def wrap_func(*args, **kwargs): 
        t1 = time() 
        result = func(*args, **kwargs) 
        t2 = time() 
        print((t2-t1)) #f'Function {func.__name__!r} executed in {(t2-t1):.4f} s'
        return result 
    return wrap_func 

##### begin of UI class #####
class App:
    def __init__(self, root):
        # general settings
        self.root = root
        self.root.title('Image Processing')
        
        current_row = 0
        settings_frame = Frame(root)
        settings_frame['borderwidth'] = 2
        settings_frame['relief'] = 'groove'
        settings_frame.grid(row=current_row, column =0,columnspan=2)

        upsampling_values = [2**0,2**1,2**2,2**3,2**4,2**5,2**6,2**7,2**8,2**9,2**10]

        Label(settings_frame, text='galvo sin correction:').grid(row=current_row, column=0)
        current_row += 1

        self.do_FDML_correction = BooleanVar(value=True)
        FDML_correction_checkbox = Checkbutton(settings_frame, text='X-FDML 4 buffers correction', variable=self.do_FDML_correction, command=self.X_correction_flipflop_fdml)
        FDML_correction_checkbox.grid(row=current_row, column=1,columnspan=3)

        self.do_x_correction = BooleanVar(value=False)
        do_x_correction_checkbox = Checkbutton(settings_frame, text='X', variable=self.do_x_correction, command=self.X_correction_flipflop_galvo)
        do_x_correction_checkbox.grid(row=current_row, column=0)
        current_row += 1

        self.do_y_correction = BooleanVar(value=True)
        do_y_correction_checkbox = Checkbutton(settings_frame, text='Y', variable=self.do_y_correction)
        do_y_correction_checkbox.grid(row=current_row, column=0)

        self.rolltrigger = IntVar(value=0)
        Label(settings_frame, text='trigger adjust (roll data by n samples):').grid(row=current_row, column=1)
        rolltrigger_spinbox = Spinbox(settings_frame, from_=-100, to=100, width=4, textvariable=self.rolltrigger)
        rolltrigger_spinbox.set(self.rolltrigger.get())
        rolltrigger_spinbox.grid(row=current_row, column=2)
        current_row += 1

        self.rolly = IntVar(value=0)
        Label(settings_frame, text='galvo phase adjust (roll every second frame by):').grid(row=current_row, column=1)
        rolly_spinbox = Spinbox(settings_frame, from_=-100, to=100, width=4, textvariable=self.rolly)
        rolly_spinbox.set(self.rolly.get())
        rolly_spinbox.grid(row=current_row, column=2)
        Button(settings_frame, text='Preview', command=self.preview_galvo_phase).grid(row=current_row, column=3)
        Button(settings_frame, text='Auto', command=self.auto_phase_y).grid(row=current_row, column=4)
        current_row += 1

        self.do_z_correction = BooleanVar(value=True)
        do_z_correction_checkbox = Checkbutton(settings_frame, text='Z', variable=self.do_z_correction)
        do_z_correction_checkbox.grid(row=current_row, column=0)
        
        self.rollz = IntVar(value=0)
        Label(settings_frame, text='phase adjust (roll every second volume by):').grid(row=current_row, column=1)
        rollz_spinbox = Spinbox(settings_frame, from_=-100, to=100, width=4, textvariable=self.rollz)
        rollz_spinbox.set(self.rollz.get())
        rollz_spinbox.grid(row=current_row, column=2)
        Button(settings_frame, text='Auto', command=self.auto_phase_z).grid(row=current_row, column=4)
        current_row += 1

        self.flatten4D = BooleanVar(value=False)   
        flatten4D_checkbox = Checkbutton(settings_frame, text='Sum 4D to 2Dt', variable=self.flatten4D)
        flatten4D_checkbox.grid(row=current_row, column=0, columnspan=1)

        Label(settings_frame, text='Upsampleing factor:').grid(row=current_row, column=1, columnspan=2)
        self.upsampling_factor_spinbox = Spinbox(settings_frame, values=upsampling_values, width=4)
        self.upsampling_factor_spinbox.set(upsampling_values[4])
        self.upsampling_factor_spinbox.grid(row=current_row, column=3)
        current_row += 1

        self.snow_threshold_spinbox = Spinbox(settings_frame, from_=0, to=65535, width=4, increment=100)
        self.snow_threshold_spinbox.set(1100)
        self.snow_threshold_spinbox.grid(row=current_row, column=3)

        self.remove_snow = BooleanVar(value=False)
        remove_snow_checkbox = Checkbutton(settings_frame, text='filter pixels above threshold', variable=self.remove_snow)
        remove_snow_checkbox.grid(row=current_row, column=0, columnspan=3)
        current_row += 1

        self.hybrid_median_filter = BooleanVar(value=False)
        apply_hybrid_median_filter_checkbox = Checkbutton(settings_frame, text='hybrid median ', variable=self.hybrid_median_filter)
        apply_hybrid_median_filter_checkbox.grid(row=current_row, column=0)

        self.include_center_pixel = BooleanVar(value=False)
        include_center_pixel_checkbox = Checkbutton(settings_frame, text='center pixel', variable=self.include_center_pixel)
        include_center_pixel_checkbox.grid(row=current_row, column=1)

        Label(settings_frame, text='filter size:').grid(row=current_row, column=2)
        self.filter_size = IntVar(value=3)
        self.filter_size_spinbox = Spinbox(settings_frame, textvariable=self.filter_size, from_=3, to=5, width=4, increment=2)
        self.filter_size_spinbox.grid(row=current_row, column=3)
        current_row += 1

        self.is_single_volume_var = BooleanVar(value=False)
        is_single_volume_checkbox = Checkbutton(settings_frame, text='is single volume', variable=self.is_single_volume_var)
        is_single_volume_checkbox.grid(row=current_row, column=0)

        self.auto_phase_per_file = BooleanVar(value=True)
        Checkbutton(settings_frame, text='auto phase per file', variable=self.auto_phase_per_file).grid(row=current_row, column=2)

        self.verbose = BooleanVar(value=False)
        verbose = Checkbutton(settings_frame, text='verbose', variable=self.verbose)
        verbose.grid(row=current_row, column=3)

        self.rescale_image = BooleanVar(value=True)
        rescale_image_checkbox = Checkbutton(settings_frame, text='rescale image', variable=self.rescale_image)
        rescale_image_checkbox.grid(row=current_row, column=1)

        # options for time ranges
        current_row = 0
        ranges_frame = Frame(root)
        ranges_frame['borderwidth'] = 2
        ranges_frame['relief'] = 'groove'
        ranges_frame.grid(row=current_row, column =2)

        Label(ranges_frame, text='time ranges (default all):').grid(row=current_row, column=0, columnspan=3)
        current_row += 1
        self.multifile_ranges = BooleanVar(value=False)
        Checkbutton(ranges_frame, text='ranges for multiple files', variable=self.multifile_ranges).grid(row=current_row, column=0, columnspan=3)
        current_row += 1
        
        #add standard text to entry
        def on_entry_click(event):
            if range_entry.get() == 'start:end':
                range_entry.delete(0, "end") # delete all the text in the entry
                range_entry.insert(0, '') #Insert blank for user input

        def on_focusout(event):
            if range_entry.get() == '':
                range_entry.insert(0, 'start:end')

        # add range on return key
        def on_return(event):
            self.add_range()
        
        
        self.new_range = StringVar()
        range_entry = Entry(ranges_frame, textvariable=self.new_range, width=13)
        range_entry.grid(row=current_row, column=1)
        range_entry.insert(0, 'start:end')
        range_entry.bind('<FocusIn>', on_entry_click)
        range_entry.bind('<FocusOut>', on_focusout)
        range_entry.bind('<Return>', on_return)

        add_button = Button(ranges_frame, text='add range', command=self.add_range)
        add_button.grid(row=current_row, column=2)
        current_row += 1

        remove_last_button = Button(ranges_frame, text='remove last', command=self.remove_last_range)
        remove_last_button.grid(row=current_row, column=2)

        self.text_ranges = Text(ranges_frame, width=10, height=5)
        self.text_ranges.grid(row=current_row, column=1, rowspan=3)
        self.text_ranges.insert(INSERT, 'Ranges:')
        self.text_ranges.config(state=DISABLED)

        # ird settings
        current_row = 0
        ird_frame = Frame(root)
        ird_frame['borderwidth'] = 2
        ird_frame['relief'] = 'groove'
        ird_frame.grid(row=current_row, column =3)
        
        Label(ird_frame, text='ird settings:').grid(row=current_row, column=0, columnspan=3)
        current_row += 1

        self.ird_2d_averaging = IntVar(value=100)
        Label(ird_frame, text='2D averaging:').grid(row=current_row, column=0)
        ird_2d_averaging_spinbox = Spinbox(ird_frame, from_=1, to=100000, width=6, textvariable=self.ird_2d_averaging)
        # ird_2d_averaging_spinbox.set(self.ird_2d_averaging.get())
        ird_2d_averaging_spinbox.grid(row=current_row, column=1)
        current_row += 1

        self.CH2 = BooleanVar(value=False)
        Checkbutton(ird_frame, text='CH 2', variable=self.CH2,  command=self.CH2_toggle).grid(row=current_row, column=0)
        self.all = BooleanVar(value=False)
        Checkbutton(ird_frame, text='all CH', variable=self.all, command=self.all_toggle).grid(row=current_row, column=1)
        current_row += 1
        # Label(ird_frame, text='PSF stack').grid(row=current_row, column=0, columnspan=3)
        # current_row += 1
        # Button(ird_frame, text='ird folder', command=self.ird_to_tiff_folder).grid(row=current_row, column=0, columnspan=3)
        # current_row += 1


        # data buttons
        open_button = Button(root, text='Open Image', command=self.open_image)
        open_button.grid(row=1, column=0, columnspan=1)
        
        process = Button(root, text='Process Image', command=self.process)
        process.grid(row=1, column=1)
    
    def ird_to_tiff_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            files = sorted(glob.glob(os.path.join(folder, '*.ird')))

    def X_correction_flipflop_galvo(self):
        if self.do_x_correction.get() == True:
            self.do_FDML_correction.set(False)
    
    def X_correction_flipflop_fdml(self):
        if self.do_FDML_correction.get() == True:
            self.do_x_correction.set(False)

    def CH2_toggle(self):
        if self.CH2.get() == True:
            self.all.set(False)
    
    def all_toggle(self):
        if self.all.get() == True:
            self.CH2.set(False)
                
    def decide_data_type(self,chanel=0):

        self.is_tiff = False
        self.is_ird = False
        self.is_single_frame = False
        self.is_single_volume = False
        self.is_2D_video = False
        self.is_3D_video = False
        self.num_channels = 1
        
        try:
            del self.original_t_dim
        except AttributeError:
            pass

        if self.filename.endswith('.ird'):
            self.is_ird = True
            self.ird_file = rawdata.InputFile()
            self.ird_file.open(self.filename)
            self.provider = rawdata.ImageDataProvider(self.ird_file,chanel)
            images = napari_streamin.arrays.VolumeArray(self.provider)
            self.num_channels = self.ird_file.numChannels()

            if images.shape[0]>1:
                self.is_3D_video = True

            if images.shape[0]==1:
                self.is_single_volume = True

            if images.shape[1]==1:
                images = napari_streamin.arrays.ImageArray(self.provider)
                images._processor.setImageAccumulation(self.ird_2d_averaging.get())
                images._processor.setUndistortion(imaging.ImageGenerator.Undistort__None)

                self.is_2D_video = True
                self.is_3D_video = False
                self.is_single_volume = False

                if images.shape[0]==1:
                    self.is_single_frame = True
                    self.is_2D_video = False

            self.original_t_dim = images.shape[0]
            shape = images.shape
        
        elif self.filename.endswith('.tif') or self.filename.endswith('.tiff'):
            self.is_tiff = True
            with tiff.TiffFile(self.filename) as tif:
                self.dim = tif.series[0].ndim
                self.tif_shape = tif.series[0].shape
                self.dtype = tif.pages[0].dtype
                self.axes = tif.series[0].axes

            if self.dim == 2:
                self.is_single_frame = True
            elif self.dim == 3 and self.is_single_volume_var.get():
                self.is_single_volume = True
            elif self.dim == 3 and not self.is_single_volume_var.get():
                self.is_2D_video = True
                self.original_t_dim = self.tif_shape[0]
            elif self.dim == 4:
                self.is_3D_video = True
                self.original_t_dim = self.tif_shape[0]
            
            else:
                print('Image dimension not supported!')
            shape = self.tif_shape
        return shape

    def open_image(self):
        self.ranges = []
        filenames = filedialog.askopenfilenames(filetypes=[("SLIDE data","*.ird"),("SLIDE data","*.tif"),("SLIDE data","*.tiff")])
        self.filenames = list(filenames)
                   
        for self.filename in self.filenames:
            shape = self.decide_data_type()
            print('Found Stack dimension: '+str(shape)+' in "' + self.filename+'"')
    
    @timer_func
    def process(self):
        self.fdml = self.do_FDML_correction.get()
        self.x_corr = self.do_x_correction.get()
        self.y_corr = self.do_y_correction.get()
        self.z_corr = self.do_z_correction.get()
        self.rescale = self.rescale_image.get()

        self.hmf = self.hybrid_median_filter.get()
        self.fSize = self.filter_size.get()
        self.cPixel = self.include_center_pixel.get()

        self.upsampling_factor = int(self.upsampling_factor_spinbox.get())
        self.melt = self.remove_snow.get()
        self.snow_threshold = int(self.snow_threshold_spinbox.get())

        manual_y, manual_z = self.rolly.get(), self.rollz.get()
        for self.filename in self.filenames:
            if len(self.filenames)>1 and not self.multifile_ranges.get(): # deactivate ranges for multiple if not marked different and reset per file
                self.ranges = [] 
            if self.auto_phase_per_file.get():
                self.auto_phase_for_file(manual_y, manual_z)
            channels = [0]
            # Multi CH support. A new Tiff is generated for each channel due to memmory limitations. If nothing is selected, CH0 is processed.
            if self.CH2.get() == True:
                channels = [1]
            if self.all.get() == True:
                channels = []
                for ch in range(self.num_channels):
                    channels.append(ch)
            
            for self.channel in channels:
                self.decide_data_type(self.channel)
                print("Processing: '"+self.filename+"' \nloading data")

                if (self.is_single_frame or self.is_single_volume) and self.is_tiff:
                    with tiff.TiffFile(self.filename) as tif:
                        data = tif.asarray()
                        if self.is_single_volume and self.rolly.get() != 0:
                            data = self.phase_shift_y(data, self.rolly.get())
                        new_shape = self.create_new_array(data)[0]
                        if self.melt:
                            snow_value = np.amax(data)
                            data = self.melt_snow(data,snow_value)
                        if self.is_single_volume:
                            remapped_image = self.process_3D(data,new_shape)
                        print('processing done')
                        self.save_image(remapped_image)

                elif self.is_3D_video:
                    self.process_4D()
                elif self.is_2D_video or self.is_single_frame:
                    self.process_2Dt()
                else:
                    print('Image dimension not supported!')
                if self.is_ird:
                    self.ird_file.close()
                self.text_ranges.delete(2.0, END)
        if self.auto_phase_per_file.get():
            # restore the manual values in the GUI
            self.rolly.set(manual_y)
            self.rollz.set(manual_z)


    def phase_shift_z(self,data,offset):
            return np.roll(data,offset,axis=0)

    def phase_shift_y(self,frames,offset,even=None):
        # galvo: roll every frame with even raw frame index along Y, in place
        # even: boolean mask of those frames (default: local index even)
        if even is None:
            even = np.arange(frames.shape[0]) % 2 == 0
        for i in np.flatnonzero(even):
            frames[i] = np.roll(frames[i],offset,axis=0)
        return frames

    @staticmethod
    def raw_even_frames(t, z_dim):
        # mask of the planes of volume t whose raw frame index is even.
        # The volume reader returns odd volumes reversed in Z (bidirectional piezo),
        # so plane i of volume t is raw frame t*z_dim+i (t even) or t*z_dim+z_dim-1-i (t odd).
        planes = np.arange(z_dim)
        if t % 2 == 1:
            planes = planes[::-1]
        return (t*z_dim + planes) % 2 == 0

    def ird_parity_sums(self, first, n_frames):
        # sums of even and of odd raw frames in [first, first+n_frames), each processed with
        # its own scan direction. Verified bit-identical to summing 1x accumulated frames,
        # and even+odd equals the native accumulation.
        p = self.provider
        dec = rawdata.ImageDecoder(p)
        proc = imaging.ImageGenerator()
        proc.setAlgorithm(imaging.ImageGenerator.Algorithm_Accumulate)
        proc.setUndistortion(imaging.ImageGenerator.Undistort__None)
        proc.setImageDimensions(p.imageWidth(), p.imageHeight(), p.samplesPerPixel(), p.interleaveLines())
        bidir = (p.scanMode() == rawdata.ScanMode_Bidirectional)
        stop = min(first+n_frames, p.numRawImages())
        sums = []
        for parity in (0, 1):
            start = first + ((parity - first) % 2)
            count = len(range(start, stop, 2))
            if count == 0:
                sums.append(None)
                continue
            proc.setImageAccumulation(count)
            dec.accumulateImages(start, count, 2)
            proc.process(dec.bufferData(), bidir and start % 2 == 1)
            sums.append(np.asarray(proc.getImage(), dtype=np.float64))
        shape = next(x.shape for x in sums if x is not None)
        return tuple(x if x is not None else np.zeros(shape) for x in sums)

    ### automatic phase estimation ###
    @staticmethod
    def best_roll(moving, fixed, axis, max_shift):
        # integer roll of 'moving' along axis that maximises the correlation with 'fixed'
        # remove the profile that is constant along the roll axis: only structure along axis counts
        m = moving.astype(np.float64); m = m - m.mean(axis=axis, keepdims=True)
        f = fixed.astype(np.float64); f = f - f.mean(axis=axis, keepdims=True)
        norm = np.sqrt((m*m).sum()*(f*f).sum())
        if norm == 0:
            return 0, 0.0
        max_shift = int(min(max_shift, moving.shape[axis]//2))
        corr = [(np.sum(np.roll(m,s,axis=axis)*f)/norm, s) for s in range(-max_shift, max_shift+1)]
        c, s = max(corr)
        return s, c

    AUTO_MIN_CORR = 0.5  # below this the estimate is not trusted

    def _first_t(self):
        return int(self.ranges[0][0]) if getattr(self, 'ranges', []) else 0

    def iter_volumes(self, t0, n_vol):
        # yields raw volumes [z,y,x] (float64) starting at volume t0
        if self.is_tiff:
            with tiff.TiffFile(self.filename) as tif:
                if self.is_single_volume:
                    yield tif.asarray().astype(np.float64)
                    return
                z_dim = self.tif_shape[-3]
                for t in range(t0, min(t0+n_vol, self.tif_shape[0])):
                    yield np.stack([tif.pages[t*z_dim+z].asarray() for z in range(z_dim)]).astype(np.float64)
        elif self.is_ird:
            irdata = napari_streamin.arrays.VolumeArray(self.provider)
            irdata._processor.setUndistortion(imaging.VolumeGenerator.Undistort__None)
            triggershift = self.rolltrigger.get()
            for t in range(t0, min(t0+n_vol, irdata.shape[0])):
                vol = np.asarray(irdata[t,:,:,:], dtype=np.float64)
                if triggershift != 0:
                    vol = np.roll(vol, triggershift)
                yield vol
            self.ird_file.close()

    def galvo_parity_sums(self, t0, n_vol=10, n_frames=20000):
        # sums of all even and all odd galvo frames (global frame index)
        if self.is_ird and (self.is_2D_video or self.is_single_frame):
            even, odd = self.ird_parity_sums(t0*self.ird_2d_averaging.get(), n_frames)
            self.ird_file.close()
            return even, odd
        if self.is_tiff and self.is_2D_video:
            with tiff.TiffFile(self.filename) as tif:
                stop = min(t0+1000, self.tif_shape[0])
                frames = [(i, tif.pages[i].asarray().astype(np.float64)) for i in range(t0, stop)]
            even = sum(f for i, f in frames if i % 2 == 0)
            odd = sum(f for i, f in frames if i % 2 == 1)
            return even, odd
        if self.is_3D_video or self.is_single_volume:
            even = odd = 0
            for i, vol in enumerate(self.iter_volumes(t0, n_vol)):
                mask = self.raw_even_frames(t0+i, vol.shape[0])
                even = even + vol[mask].sum(axis=0)
                odd = odd + vol[~mask].sum(axis=0)
            return even, odd
        print('Auto galvo phase needs more than one frame')
        return None, None

    def estimate_phase_y(self):
        # galvo phase of self.filename; returns (shift, corr) or None
        self.decide_data_type()
        even, odd = self.galvo_parity_sums(self._first_t())
        if even is None:
            return None
        return self.best_roll(even, odd, axis=0, max_shift=100)

    def estimate_phase_z(self, offset_y, n_vol=20):
        # piezo phase of self.filename (after galvo correction offset_y); returns (shift, corr) or None
        self.decide_data_type()
        if not self.is_3D_video:
            if self.is_ird:
                self.ird_file.close()
            print('Auto piezo phase needs a 3D video (at least 2 volumes)')
            return None
        t0 = self._first_t()
        even = odd = 0
        n = 0
        for i, vol in enumerate(self.iter_volumes(t0, n_vol)):
            if offset_y != 0:  # galvo correction first, as in processing
                vol = self.phase_shift_y(vol, offset_y, self.raw_even_frames(t0+i, vol.shape[0]))
            # projections along X and along Y, side by side: [z, y+x]
            proj = np.concatenate([vol.sum(axis=2), vol.sum(axis=1)], axis=1)
            if i % 2 == 0:
                even = even + proj
            else:
                odd = odd + proj
            n += 1
        if n < 2:
            print('Auto piezo phase needs at least 2 volumes')
            return None
        return self.best_roll(even, odd, axis=0, max_shift=100)

    def _select_first_file(self):
        try:
            self.filename = self.filenames[0]
            return True
        except (AttributeError, IndexError):
            print('Select a file first')
            return False

    def auto_phase_y(self):
        if not self._select_first_file():
            return
        print('estimating galvo phase ...')
        res = self.estimate_phase_y()
        if res is None:
            return
        shift, corr = res
        self.rolly.set(shift)
        print(f'galvo phase set to {shift} (correlation {corr:.3f})')
        return shift

    def auto_phase_z(self):
        if not self._select_first_file():
            return
        print('estimating piezo phase ...')
        res = self.estimate_phase_z(self.rolly.get())
        if res is None:
            return
        shift, corr = res
        self.rollz.set(shift)
        print(f'piezo phase set to {shift} (correlation {corr:.3f})')
        return shift

    def auto_phase_for_file(self, manual_y, manual_z):
        # per-file estimate for batch processing; falls back to the manual values
        res = self.estimate_phase_y()
        y = manual_y
        if res is not None:
            shift, corr = res
            if corr >= self.AUTO_MIN_CORR:
                y = shift
            else:
                print(f'Warning: galvo phase estimate {shift} unreliable (correlation {corr:.3f}), using {manual_y}')
        z = manual_z
        if self.is_3D_video:
            res = self.estimate_phase_z(y)
            if res is not None:
                shift, corr = res
                if corr >= self.AUTO_MIN_CORR:
                    z = shift
                else:
                    print(f'Warning: piezo phase estimate {shift} unreliable (correlation {corr:.3f}), using {manual_z}')
        self.rolly.set(y)
        self.rollz.set(z)
        print(f'auto phase for "{os.path.basename(self.filename)}": galvo {y}, piezo {z}')

    ### galvo phase preview ###
    def load_preview_stack(self, n_frames=64):
        # returns raw frames [n,y,x] and mask of frames with even raw frame index
        try:
            filename = self.filenames[0]
        except (AttributeError, IndexError):
            print('Select a file first')
            return None, 0
        self.filename = filename
        self.decide_data_type()
        t0 = int(self.ranges[0][0]) if getattr(self, 'ranges', []) else 0

        if self.is_tiff:
            with tiff.TiffFile(filename) as tif:
                if self.is_3D_video:
                    z_dim = self.tif_shape[-3]
                    stack = np.stack([tif.pages[t0*z_dim+z].asarray() for z in range(z_dim)])
                    return stack, self.raw_even_frames(t0, z_dim)
                if self.is_single_volume:
                    stack = tif.asarray()
                    return stack, self.raw_even_frames(0, stack.shape[0])
                if self.is_2D_video:
                    stop = min(t0+n_frames, self.tif_shape[0])
                    return np.stack([tif.pages[i].asarray() for i in range(t0,stop)]), np.arange(t0,stop) % 2 == 0
            print('Preview needs more than one frame')
            return None, 0

        if self.is_ird:
            triggershift = self.rolltrigger.get()
            if self.is_3D_video or self.is_single_volume:
                irdata = napari_streamin.arrays.VolumeArray(self.provider)
                irdata._processor.setUndistortion(imaging.VolumeGenerator.Undistort__None)
                stack = np.asarray(irdata[t0,:,:,:], dtype=np.uint16)
                even = self.raw_even_frames(t0, stack.shape[0])
            else:
                # sums of even / odd raw strokes from output frame t0 on (at least 1000 raw frames)
                start = t0*self.ird_2d_averaging.get()
                n_raw = max(self.ird_2d_averaging.get(), 1000)
                stack = np.stack(self.ird_parity_sums(start, n_raw))
                even = np.array([True, False])  # stack[0] = even frames, stack[1] = odd frames
            self.ird_file.close()
            if triggershift != 0:
                stack = np.roll(stack,triggershift)
            return stack, even
        return None, 0

    @staticmethod
    def to_photoimage(img, size=400, green=None):
        # contrast stretch + nearest resize, rendered as PGM/PPM (no extra packages)
        # with green given: magenta = img, green = green
        def stretch(a):
            a = a.astype(np.float32)
            lo, hi = np.percentile(a,0.5), np.percentile(a,99.5)
            return np.clip((a-lo)/max(hi-lo,1e-6),0,1)*255
        h, w = img.shape
        scale = size/max(h,w)
        nh, nw = max(1,int(round(h*scale))), max(1,int(round(w*scale)))
        idx = ((np.arange(nh)*h//nh)[:,None], (np.arange(nw)*w//nw)[None,:])
        a = stretch(img)[idx].astype(np.uint8)
        if green is None:
            header = f'P5 {nw} {nh} 255 '.encode()
            return PhotoImage(data=header+a.tobytes(), format='PPM')
        g = stretch(green)[idx].astype(np.uint8)
        rgb = np.stack([a, g, a], axis=-1)
        header = f'P6 {nw} {nh} 255 '.encode()
        return PhotoImage(data=header+rgb.tobytes(), format='PPM')

    def preview_galvo_phase(self):
        stack, even = self.load_preview_stack()
        if stack is None:
            return
        if stack.shape[0] < 2:
            print('Preview needs more than one frame')
            return

        win = Toplevel(self.root)
        win.title('Galvo phase preview  ('+os.path.basename(self.filename)+')')
        Label(win, text='mean over frames (Y-X)').grid(row=0, column=0)
        Label(win, text='overlay: even frames (magenta) / odd frames (green)').grid(row=0, column=1)
        left, right = Label(win), Label(win)
        left.grid(row=1, column=0, padx=4, pady=4)
        right.grid(row=1, column=1, padx=4, pady=4)

        offset_var = IntVar(value=self.rolly.get())
        Label(win, text='galvo phase (roll every second frame by):').grid(row=2, column=0, sticky='e')
        Spinbox(win, from_=-100, to=100, width=5, textvariable=offset_var).grid(row=2, column=1, sticky='w')

        def update(*args):
            try:
                offset = int(offset_var.get())
            except (TclError, ValueError):
                return
            frames = self.phase_shift_y(stack.copy(), offset, even)
            mean_img = frames.mean(axis=0)
            win.img_l = self.to_photoimage(mean_img)
            win.img_r = self.to_photoimage(frames[even].mean(axis=0), green=frames[~even].mean(axis=0))
            left.configure(image=win.img_l)
            right.configure(image=win.img_r)

        def apply():
            self.rolly.set(offset_var.get())
            print('galvo phase set to '+str(self.rolly.get()))

        def auto():
            shift, corr = self.best_roll(stack[even].sum(axis=0), stack[~even].sum(axis=0), axis=0, max_shift=100)
            print(f'galvo phase estimate: {shift} (correlation {corr:.3f})')
            offset_var.set(shift)

        offset_var.trace_add('write', update)
        Button(win, text='Auto', command=auto).grid(row=3, column=0, pady=4)
        Button(win, text='Apply to processing', command=apply).grid(row=3, column=1, pady=4)
        update()
        
        
    def add_range(self):
        self.text_ranges.config(state=NORMAL)
        self.text_ranges.delete(2.0, END)
        try:
            if not self.new_range.get() == '':
                a,b=self.new_range.get().replace(' ','').split(':')
                if (a,b) not in self.ranges and int(a) < self.original_t_dim and int(b)<=self.original_t_dim:
                    new_start,new_end = a,b
                    self.ranges.append((new_start,new_end))
            for start,end in self.ranges:
                self.text_ranges.insert(INSERT, '\n'+start+':'+end)
            self.new_range.set('')
        except AttributeError:
                    print('Select a file first')
        self.text_ranges.config(state=DISABLED)

    def remove_last_range(self):
        self.ranges.pop()
        self.add_range()


    def calc_t_dim(self,tif_shape):
        new_t_dim = 0

        for start,end in self.ranges:
            new_t_dim = new_t_dim+int(end)-int(start)

        if new_t_dim > 0:
            t_dim = new_t_dim
            if len(tif_shape) == 3:
                tif_shape = (t_dim,tif_shape[-2],tif_shape[-1])
                z_dim = 1
                if new_t_dim == 1:
                    self.is_single_frame = True
                    self.is_2D_video = False
            else:
                tif_shape = (t_dim,tif_shape[-3],tif_shape[-2],tif_shape[-1])
                z_dim = tif_shape[-3]
        else:
            t_dim = tif_shape[0]
        return t_dim, z_dim, tif_shape
    
        
    def memap(self,shape,name='_TEMP'):
            # create a memmory mapped array to enable processing of larger than RAM files:
            if self.is_tiff:
                memmap_filename = self.filename.replace('.tif',name+'.tif')
            elif self.is_ird:
                memmap_filename = self.filename.replace('.ird',name+'.tif')
            if '_TEMP' in memmap_filename:
                self.in_memmap_filename = memmap_filename
            else:
                self.out_memmap_filename = memmap_filename

            print('Creating memap file, might take a while, shape: '+str(shape))
            try:
                dtype = self.dtype
            except AttributeError:
                dtype = 'uint16'
            # create an empty OME-TIFF file
            start=timer()
            tiff.imwrite(memmap_filename, shape=shape, dtype=dtype, metadata={'axes': self.axes})
            print('Memap file created in ' + str(timer()-start))
        
            # memory map numpy array to data in OME-TIFF file
            memap_stack = tiff.memmap(memmap_filename)
            return memap_stack
    

    def create_new_array(self,data): 
        memmap = False
        if not self.is_2D_video:
            x_dim = data.shape[-1]
            y_dim = data.shape[-2]
            try:
                z_dim = data.shape[-3]
            except IndexError:
                z_dim = 1
            try:
                t_dim = data.shape[-4]
            except IndexError:
                t_dim = 1
        else:
            x_dim = data.shape[-1]
            y_dim = data.shape[-2]
            z_dim = 1
            try:
                t_dim = data.shape[-3]
            except IndexError:
                t_dim = 1
 
        if self.rescale_image.get():
            if self.do_FDML_correction.get():
                x_dim = int(round(x_dim*np.sqrt(2)/(1/2*np.pi)))
            elif self.do_x_correction.get():
                x_dim = int(round(x_dim*2/np.pi))
            if self.do_y_correction.get():
                y_dim = int(round(y_dim*2/np.pi))
            if self.do_z_correction.get():
                try:
                    z_dim = int(round(z_dim*2/np.pi))
                except UnboundLocalError:
                    z_dim = 1

        if self.is_single_frame:
            shape = (y_dim,x_dim)
            new_array = np.zeros(shape,dtype='uint16')

        if self.is_single_volume:
            shape = (z_dim,y_dim,x_dim)
            new_array = np.zeros(shape,dtype='uint16')

        if self.is_2D_video:
            shape = (t_dim,y_dim,x_dim)
            memmap, new_array = self.initialize_data_array(shape,name='_processed')
                
        if self.is_3D_video:
            shape = (t_dim,z_dim,y_dim,x_dim)
            memmap, new_array = self.initialize_data_array(shape,name='_processed')
        self.image_out_shape = (t_dim,z_dim,y_dim,x_dim)
        return new_array, memmap


    def load_ird(self, sections, snow_value=0, in_memmap=False, is2Dt=False):
        # import napari_streamin.arrays
        # import imaging # needed to change parameters such as undistort algorithm or sample processor
        triggershift = self.rolltrigger.get()
        match is2Dt:
            case False:
                irdata = napari_streamin.arrays.VolumeArray(self.provider)
                
                self.axes = 'QQYX'
                irdata._processor.setUndistortion(imaging.VolumeGenerator.Undistort__None)

            case True:
                irdata = napari_streamin.arrays.ImageArray(self.provider)
                irdata.image_averaging = self.ird_2d_averaging.get()
                self.axes = 'QYX'
                irdata._processor.setImageAccumulation(self.ird_2d_averaging.get())
                irdata._processor.setUndistortion(imaging.ImageGenerator.Undistort__None)

        tif_shape = irdata.shape
        t_dim, z_dim, tif_shape = self.calc_t_dim(tif_shape)

        in_memmap, data = self.initialize_data_array(tif_shape)

        match is2Dt:
            case False:        
                for index in range(t_dim):
                    data[index] = irdata[sections[index],:,:,:]
                    if self.melt:
                        snow_value = np.maximum(snow_value,np.amax(data[index,:,:,:]))

            case True:
                offset_y = self.rolly.get()
                if offset_y != 0:
                    # galvo phase must be corrected per raw frame (up/down stroke alternate):
                    # accumulate even and odd raw frames separately, roll even sum, add
                    n_avg = self.ird_2d_averaging.get()
                    print(f'galvo phase correction on raw frames ({n_avg} frames accumulated)')
                for index in range(t_dim):
                    if offset_y != 0:
                        even, odd = self.ird_parity_sums(int(sections[index])*n_avg, n_avg)
                        acc = np.roll(even, offset_y, axis=0) + odd
                        if acc.max() > 65535:
                            print(f'Warning: frame {index} exceeds uint16 and is clipped')
                        data[index] = np.clip(acc,0,65535).astype(np.uint16)
                    else:
                        data[index] = irdata[sections[index],:,:]
                    if self.melt:
                        snow_value = np.maximum(snow_value,np.amax(data[index,:,:]))
                data = np.squeeze(data)
        if triggershift != 0:
            data = np.roll(data,triggershift)
        return data, t_dim, snow_value, in_memmap

    def initialize_data_array(self, tif_shape, name=''):
        memmap = False
        try:
            data = np.zeros(tif_shape,dtype=np.uint16)
        except np.core._exceptions._ArrayMemoryError:
            memmap = True
            print('MemoryError: File too large for RAM, writing original data to memmap')
            data = self.memap(tif_shape,name=name)
            print('Writing data to memory-mapped array')
        return memmap,data


    def create_section_indices(self):
        if self.ranges == []:
            self.ranges = [(0,self.original_t_dim)]

        # make sections iterable for loop
        for start,end in self.ranges:
            start,end = int(start),int(end)
            try:
                sections = np.append(sections,np.arange(start,end))
            except UnboundLocalError:
                sections = np.arange(start,end)
        return sections  


    def process_4D(self):
        snow_value = 0    

        sections = self.create_section_indices()               

        if self.is_ird:
            data, t_dim, snow_value, in_memmap = self.load_ird(sections)
                            

        elif self.is_tiff:   
            t_dim, z_dim, tif_shape = self.calc_t_dim(self.tif_shape)  
            # Load data either in RAM or as memmap
            in_memmap, data = self.initialize_data_array(tif_shape)

            with tiff.TiffFile(self.filename) as tif:
                for timepoints in range(t_dim):
                    for planes in range(z_dim):
                        data[timepoints,planes] = tif.pages[sections[timepoints]*z_dim+planes].asarray()
                        if self.melt:
                            snow_value = np.maximum(snow_value,np.amax(data[timepoints,planes]))
                    if timepoints % 50 == 0:
                        print('loading '+ str(timepoints) + '/' + str(t_dim) + ' volumes')
        print('Data loaded')

        offset_y = self.rolly.get()
        if offset_y != 0:
            #roll every 2nd galvo frame (global frame index)
            z_planes = data.shape[1]
            for timestep in range(t_dim):
                data[timestep] = self.phase_shift_y(data[timestep], offset_y, self.raw_even_frames(int(sections[timestep]), z_planes))

        offset = self.rollz.get()
        if offset != 0:
            #roll every 2nd volume
            for timestep in range(t_dim):
                if timestep % 2 == 0:
                    data[timestep] = self.phase_shift_z(data[timestep], offset)

        # melt snow if selected
        if self.melt:
            for timestep in range(t_dim):
                data[timestep] = self.melt_snow(data[timestep],snow_value)
                if timestep % 50 == 0:
                    print('removed snow in '+str(timestep)+' Volumes')
        if self.rescale_image.get():
            print('Creating tif with corrected aspect ratio')
        new_shape,out_memmap = self.create_new_array(data)

        # process data
        print('filtering data')
        if self.do_z_correction.get() or self.do_y_correction.get() or self.do_x_correction.get() or self.do_FDML_correction.get() or self.hybrid_median_filter.get():
            for timestep in range(t_dim):
                new_shape[timestep] = self.process_3D(data[timestep],new_shape[0])
                if timestep % 20 == 0:
                    print(str(timestep)+' volumes corrected')

        if self.is_ird:
                self.ird_file.close()
        if in_memmap:
            data.flush()

        if self.flatten4D.get():
            print('Flattening 4D data')
            new_shape = flatten_4D(new_shape)
            data = flatten_4D(data)
        
        self.save_data(data,new_shape,in_memmap,out_memmap) 


    def process_2Dt(self):
        snow_value = 0

        sections = self.create_section_indices()

        if self.is_ird:
            data, t_dim, snow_value, in_memmap = self.load_ird(sections,is2Dt=True)
            
        elif self.is_tiff:
            t_dim, z_dim, tif_shape = self.calc_t_dim(self.tif_shape)  
            # Load data either in RAM or as memmap
            in_memmap, data = self.initialize_data_array(tif_shape)

            with tiff.TiffFile(self.filename) as tif:
                for timepoints in range(t_dim):
                    data[timepoints] = tif.pages[sections[timepoints]].asarray()
                    if self.melt:
                        snow_value = np.maximum(snow_value,np.amax(data[timepoints]))
                    if timepoints % 50 == 0:
                        print('loading '+ str(timepoints) + '/' + str(t_dim) + ' volumes')
        print('Data loaded')

        offset_y = self.rolly.get()
        if offset_y != 0 and self.is_2D_video and self.is_tiff:
            #roll every 2nd galvo frame
            for timestep in range(t_dim):
                if int(sections[timestep]) % 2 == 0:
                    data[timestep] = np.roll(data[timestep], offset_y, axis=0)
            
        # melt snow 2D if selected
        if self.melt:
            print('Max Snow value: '+str(snow_value) + ' filtering all values above ' + str(self.snow_threshold))
            for timestep in np.arange(t_dim): 
                data[timestep] = self.melt_snow(data[timestep],snow_value)
            print('Snow removed')

        # create new array with corrected aspect ratio
        new_shape,out_memmap = self.create_new_array(data)

        if self.is_2D_video:
            for timestep in np.arange(t_dim): 
                new_shape[timestep] = self.process_2D(data[timestep],new_shape[0])
                if timestep % 50 == 0:
                    print('Frame '+str(timestep)+' corrected')
        elif self.is_single_frame:
            new_shape = self.process_2D(data,new_shape)
            

        self.save_data(data,new_shape,in_memmap,out_memmap)          
        return


    def process_3D(self,data,shape_array):

        if self.x_corr or self.fdml:
            remapped_data = np.zeros((data.shape[0],data.shape[1],shape_array.shape[2]),dtype = 'uint16')
            remapped_data = np.swapaxes(remapped_data,1,2)
            shape_array = np.swapaxes(shape_array,1,2)
            data = np.swapaxes(data,1,2)

            remapped_data = remapping3D(data,shape_array,self.upsampling_factor,self.fdml)
            
            shape_array = np.swapaxes(shape_array,1,2)
            data = remapped_data
            data = np.swapaxes(data,1,2)

        if self.y_corr:
            remapped_data = np.zeros((data.shape[0],shape_array.shape[1],data.shape[2]),dtype = 'uint16')
            remapped_data = remapping3D(data,shape_array,self.upsampling_factor)
            data = remapped_data

        if self.z_corr:
            remapped_data = np.zeros((shape_array.shape[0],data.shape[1],data.shape[2]),dtype = 'uint16')
            shape_array = np.swapaxes(shape_array,0,1)
            remapped_data = np.swapaxes(remapped_data,0,1)
            data = np.swapaxes(data,0,1)
            
            remapped_data = remapping3D(data,shape_array,self.upsampling_factor)
            
            data=remapped_data
            data = np.swapaxes(data,0,1)

        if self.hmf:
            data = hybrid_3d_median_filter(data,include_center_pixel=self.cPixel)
        return data

    def process_2D(self,data,shape_array):


        if not self.x_corr and not self.fdml and not self.y_corr:
            remapped_image = data

        if self.y_corr:
            remapped_image = remapping2D(data,shape_array,self.upsampling_factor)
            data=remapped_image

        if self.x_corr or self.fdml:
            shape_array = np.swapaxes(shape_array,0,1)
            remapped_image = np.swapaxes(data,0,1)
            remapped_image = remapping2D(remapped_image,shape_array,self.upsampling_factor,self.fdml)
            remapped_image = np.swapaxes(remapped_image,0,1)

        if self.hmf:
            remapped_image = hybrid_2d_median_filter(remapped_image,include_center_pixel=self.cPixel,filtersize=self.fSize)
        return remapped_image

### Snow removal ###

    def melt_snow(self,data,snow_value):
        if self.verbose.get():
            print('Max Snow value: '+str(snow_value))
            print('Removing snow above '+str(self.snow_threshold))
        filtered_data = data.copy()
        snow_coords = list(zip(*np.where(data > self.snow_threshold)))
        x_dim = data.shape[-1]
        extended_coords=[]
        if data.ndim == 2:
            kernel = np.ones((3,3))/6
            kernel[1,:] = 0
            padded = np.pad(data, ((1,1),(1,1)), mode='reflect')

            # extend snow coordinates to include neighbouring pixels in x direction
            for flakes in snow_coords:
                if flakes[-1]-1 >= 0:
                    extended_coords.append([flakes[-2], flakes[-1]-1])

                extended_coords.append([flakes[-2], flakes[-1]])

                if flakes[-1]+1 <= x_dim-2:
                    extended_coords.append([flakes[-2], flakes[-1]+1])

                if flakes[-1]+2 <= x_dim-3:
                    extended_coords.append([flakes[-2], flakes[-1]+2])

            # remove duplicates
            new_snow_coords = list(set(map(tuple,extended_coords)))

            # filter snow
            for flakes in new_snow_coords:
                y, x = flakes
                filtered_data[flakes] = np.round(np.sum(padded[y:y+3, x:x+3] * kernel)).astype('uint16')

        elif data.ndim == 3:
            kernel = np.ones((3,3,3))/24
            kernel[1,1,:] = 0
            padded = np.pad(data, ((1,1),(1,1),(1,1)), mode='reflect')

            # extend snow coordinates to include neighbouring pixels in x direction
            for flakes in snow_coords:
                if flakes[-1]-1 >= 0:
                    extended_coords.append([flakes[-3], flakes[-2], flakes[-1]-1])

                extended_coords.append([flakes[-3], flakes[-2], flakes[-1]])

                if flakes[-1]+1 <= x_dim-2:
                    extended_coords.append([flakes[-3], flakes[-2], flakes[-1]+1])

                if flakes[-1]+2 <= x_dim-3:
                    extended_coords.append([flakes[-3], flakes[-2], flakes[-1]+2])

            # remove duplicates
            new_snow_coords = list(set(map(tuple,extended_coords)))

            # filter snow
            for flakes in new_snow_coords:
                z, y, x = flakes
                filtered_data[flakes] = int(np.round(np.sum(padded[z:z+3, y:y+3, x:x+3] * kernel)))

        return filtered_data

    def make_metadata(self):
        if not self.is_ird:
            return {'axes': self.get_axes()}
        
        averaging = 1 
        meta3D = {}
        ird_metadata = create_metadata(self.ird_file)
        px_size_x =round(float(ird_metadata['MM/Machine/ScaleX'])*float(ird_metadata['MM/Laser/SweepRange'])/self.image_out_shape[-1],2)
        px_size_y =round(float(ird_metadata['MM/Machine/ScaleY'])*float(ird_metadata['MM/FunX/SineAmplitude'])/self.image_out_shape[-2],2)
        px_size_z =round(float(ird_metadata['MM/Machine/ScaleZ'])*float(ird_metadata['MM/FunY/SineAmplitude'])/self.image_out_shape[-3],2) 
        self.sweep_range = float(ird_metadata['MM/Laser/SweepRange'])

        if self.is_2D_video:
            averaging = self.ird_2d_averaging.get()
            time_increment = 1/(float(ird_metadata['MM/Laser/SweepFrequency'])*1e6/(float(ird_metadata['MM/FunX/SineLength'])*2))
        elif self.is_3D_video:
            time_increment = 1/(float(ird_metadata['MM/Laser/SweepFrequency'])*1e6/(float(ird_metadata['MM/FunX/SineLength'])*2*float(ird_metadata['MM/FunY/SineLength'])))
            meta3D = {
                'PhysicalSizeZ': px_size_z,
                'PhysicalSizeZUnit': 'µm',
                'spacing': px_size_z,
                }
        else:
            time_increment = 1

        metadata = {
            'axes': self.get_axes(),
            'TimeIncrement': time_increment*averaging,
            'TimeIncrementUnit': 's',
            # 'PhysicalSizeX': px_size_x,
            # 'PhysicalSizeXUnit': 'µm',
            # 'PhysicalSizeY': px_size_y,
            # 'PhysicalSizeYUnit': 'µm',
            'fps': 1/(time_increment*averaging),
        }
        metadata.update(meta3D)
        return metadata
    
    def save_data(self,data,new_shape,in_memmap,out_memmap):
        print('Saving data')
        if not np.any(new_shape):
            if in_memmap:
                data.flush()
                try:
                    path=self.in_memmap_filename.replace('_TEMP','_processed')
                except:
                    pass
                try:
                    os.rename(self.in_memmap_filename,path)
                    self.compress_image(path) 
                except:
                    self.compress_image(self.in_memmap_filename) 
            else:    
                self.save_image(data)
        else:
            if in_memmap:
                try:
                    data.flush()
                    os.remove(self.in_memmap_filename)
                except:
                    pass
            del data
            gc.collect()
            if out_memmap:
                try:
                    new_shape.flush()
                    
                    self.compress_image(self.out_memmap_filename)
                except:
                    pass
            else:
                self.save_image(new_shape)     
        return
    
    def get_axes(self):
        if self.is_single_frame:
            axes = 'YX'
        elif self.is_2D_video:
            axes = 'TYX'
        elif self.is_single_volume:
            axes = 'TYX'
        else:
            axes = 'TZYX'
        if self.flatten4D.get():
            axes = 'TYX'
        return axes
    
    def set_filename(self):
        
        processing = ([self.fdml,self.x_corr,self.y_corr,self.z_corr,self.rescale])

        modstring = ''

        if self.is_ird:
            modstring = f'_{int(self.sweep_range)}nm_sweep'

            if self.CH2.get() == True or self.all.get() == True:
                modstring = modstring + f'_CH{self.channel+1}'

            if self.is_single_frame or self.is_2D_video:
                modstring = modstring+f'_{str(self.ird_2d_averaging.get())}x_acc'

        if self.hmf:
            if self.is_single_frame or self.is_2D_video:
                if self.cPixel:
                    modstring=modstring+f'_hmf-{self.fSize}x{self.fSize}+'
                else:
                    modstring=modstring+f'_hmf-{self.fSize}x{self.fSize}-'
            else:
                if self.cPixel:
                    modstring=modstring+f'_hmf+'
                else:
                    modstring=modstring+f'_hmf-'

        if self.rollz.get() != 0 and self.is_3D_video:
            modstring = modstring + f'_rollz_{self.rollz.get()}'
        if self.rolly.get() != 0:
            modstring = modstring + f'_rolly_{self.rolly.get()}'

        filename_out = self.filename.replace('.ome','').replace('.tif', '_processed.ome.tif').replace('.ird', '_processed.ome.tif')
        if not any(processing):
            filename_out = filename_out.replace(f'_processed.ome.tif',f'{modstring}.ome.tif')
        else:
            filename_out = filename_out.replace(f'.ome.tif',f'{modstring}.ome.tif')
        return filename_out
    
    def save_image(self,data):
        print('compressing and saving data')
        metadata = self.make_metadata()
        self.set_filename()
        tiff.imwrite(
            self.set_filename(),            
            data,
            ome=TRUE,
            
            bigtiff=TRUE,
            photometric='minisblack',
            compression='zlib',
            compressionargs={'level': 6},
            metadata=metadata
            )
        del data
        gc.collect()
        print('Data compressed and saved')

    def compress_image(self,path):
        print('attempting data compression')
        metadata = self.make_metadata()
        try:
            with tiff.TiffFile(path) as tif:
                data = tif.asarray()              
                tiff.imwrite(self.set_filename(),
                    data,
                    ome=TRUE,
                    bigtiff=TRUE,
                    photometric='minisblack',
                    compression='zlib',
                    compressionargs={'level': 8},
                    metadata=metadata
                    )
            print('Data compressed and saved')
        except np.core._exceptions._ArrayMemoryError:
            print('Data too large for RAM, saved uncompressed data instead')
        return                        

if __name__ == '__main__':
    root = Tk()
    app = App(root)
    root.mainloop()

# %%
