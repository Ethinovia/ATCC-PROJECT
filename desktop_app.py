import os
import threading
import traceback
from datetime import datetime

import PySimpleGUI as sg

from atcc_pipeline import process_video


def run_processing(values, window):
    try:
        video_path = values['-VIDEO-']
        output_dir = values['-OUTPUT-']
        weights = values['-WEIGHTS-'] or 'yolov8n.pt'
        conf = float(values['-CONF-'])
        iou = float(values['-IOU-'])
        device = values['-DEVICE-']
        viz = values['-VIZ-']

        if values['-CUSTOM_LINE-']:
            x1 = int(values['-X1-'])
            y1 = int(values['-Y1-'])
            x2 = int(values['-X2-'])
            y2 = int(values['-Y2-'])
            line_p1 = (x1, y1)
            line_p2 = (x2, y2)
        else:
            line_p1 = None
            line_p2 = None

        window['-STATUS-'].update('Running... This may take a while.')
        outputs = process_video(
            video_path=video_path,
            output_dir=output_dir,
            model_weights=weights,
            confidence_threshold=conf,
            iou_threshold=iou,
            device=device,
            line_p1=line_p1,
            line_p2=line_p2,
            save_visualization=viz,
        )
        window['-STATUS-'].update('Done')
        window['-EVENTS-'].update(outputs.get('events_csv', ''))
        window['-COUNTS-'].update(outputs.get('counts_csv', ''))
        window['-ANNOT-'].update(outputs.get('annotated_video', ''))
        sg.popup_ok('Processing Completed', title='ATCC', keep_on_top=True)
    except Exception as e:
        tb = traceback.format_exc()
        window['-STATUS-'].update(f'Error: {e}')
        sg.popup_error(f"Error: {e}\n\n{tb}", title='ATCC Error', keep_on_top=True)


def main():
    sg.theme('SystemDefault')

    file_section = [
        [sg.Text('Video File', size=(15, 1)), sg.Input(key='-VIDEO-', enable_events=True), sg.FileBrowse(file_types=(('Video Files', '*.mp4;*.avi;*.mkv'),))],
        [sg.Text('Output Folder', size=(15, 1)), sg.Input(key='-OUTPUT-'), sg.FolderBrowse()],
    ]

    model_section = [
        [sg.Text('Weights', size=(15, 1)), sg.Input('yolov8n.pt', key='-WEIGHTS-'), sg.Text('Device'), sg.Combo(['auto', 'cpu', 'cuda'], default_value='auto', key='-DEVICE-', readonly=True)],
        [sg.Text('Confidence', size=(15, 1)), sg.Input('0.3', key='-CONF-', size=(10, 1)), sg.Text('IoU'), sg.Input('0.5', key='-IOU-', size=(10, 1)), sg.Checkbox('Save annotated video', key='-VIZ-')],
    ]

    line_section = [
        [sg.Checkbox('Use custom counting line', key='-CUSTOM_LINE-')],
        [sg.Text('x1'), sg.Input('0', key='-X1-', size=(6, 1)), sg.Text('y1'), sg.Input('360', key='-Y1-', size=(6, 1)),
         sg.Text('x2'), sg.Input('1280', key='-X2-', size=(6, 1)), sg.Text('y2'), sg.Input('360', key='-Y2-', size=(6, 1))],
    ]

    outputs_section = [
        [sg.Text('Events CSV'), sg.Input(readonly=True, key='-EVENTS-', size=(60, 1)), sg.Button('Open', key='-OPEN_EVENTS-')],
        [sg.Text('Counts CSV'), sg.Input(readonly=True, key='-COUNTS-', size=(60, 1)), sg.Button('Open', key='-OPEN_COUNTS-')],
        [sg.Text('Annotated Video'), sg.Input(readonly=True, key='-ANNOT-', size=(60, 1)), sg.Button('Open', key='-OPEN_ANNOT-')],
    ]

    layout = [
        [sg.Frame('Files', file_section)],
        [sg.Frame('Model & Inference', model_section)],
        [sg.Frame('Counting Line', line_section)],
        [sg.HorizontalSeparator()],
        [sg.Button('Run', key='-RUN-', size=(12, 1), button_color=('white', '#0078D7')), sg.Text('Status:'), sg.Text('-', key='-STATUS-')],
        [sg.HorizontalSeparator()],
        [sg.Frame('Outputs', outputs_section)],
    ]

    window = sg.Window('ATCC Desktop', layout, finalize=True)

    while True:
        event, values = window.read()
        if event == sg.WINDOW_CLOSED:
            break

        if event == '-RUN-':
            if not values['-VIDEO-'] or not os.path.exists(values['-VIDEO-']):
                sg.popup_error('Please select a valid video file', keep_on_top=True)
                continue
            if not values['-OUTPUT-']:
                values['-OUTPUT-'] = os.path.join(os.path.dirname(values['-VIDEO-']), 'atcc_outputs')
            os.makedirs(values['-OUTPUT-'], exist_ok=True)

            threading.Thread(target=run_processing, args=(values, window), daemon=True).start()

        if event == '-OPEN_EVENTS-':
            path = values['-EVENTS-']
            if path and os.path.exists(path):
                sg.popup_scrolled(open(path, 'r').read(), title='Events CSV Preview', size=(100, 30))
        if event == '-OPEN_COUNTS-':
            path = values['-COUNTS-']
            if path and os.path.exists(path):
                sg.popup_scrolled(open(path, 'r').read(), title='Counts CSV Preview', size=(60, 20))
        if event == '-OPEN_ANNOT-':
            path = values['-ANNOT-']
            if path and os.path.exists(path):
                sg.popup('Annotated video saved at:\n' + path, keep_on_top=True)

    window.close()


if __name__ == '__main__':
    main()
