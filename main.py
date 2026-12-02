import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from rocketlander.app import main

    main()
