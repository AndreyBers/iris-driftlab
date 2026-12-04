"""Команды этапов пайплайна."""
import argparse


def run_pipeline(monitor, train, register):
    # При отсутствии drift следующие этапы не выполняются.
    if monitor()['eligible']:
        train()
        register()


def initialize():
    from config import LOCK
    from iris_ml.registry import bootstrap
    with LOCK:
        bootstrap()


def main():
    from iris_ml.workflow import monitor, finish
    from iris_ml.automl import train
    from iris_ml.registry import stage_candidate
    commands = {'bootstrap': initialize, 'monitor': monitor, 'train': train, 'register': stage_candidate,
                'finish': finish, 'run': lambda: run_pipeline(monitor, train, stage_candidate)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=commands)
    commands[parser.parse_args().command]()


if __name__ == '__main__':
    main()
