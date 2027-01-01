package ca.bomberfish.metalgldrv.fabric;

import static org.lwjgl.sdl.SDLInit.*;
import static org.lwjgl.sdl.SDLVideo.*;
import static org.lwjgl.opengl.GL11C.*;
import java.nio.file.Files;
import java.nio.file.Path;
import org.lwjgl.opengl.GL;

/** Switch modes on a single SDL context with a real drawable and the bundled driver. */
public class LiveWindowTest {
    private static void require(boolean ok) {
        if (!ok) throw new AssertionError(org.lwjgl.sdl.SDLError.SDL_GetError());
    }

    public static void main(String[] args) throws Exception {
        Path dir = Files.createDirectories(Path.of(args[0]));
        Path file = dir.resolve(Bootstrap.CONFIG_FILE);
        Files.writeString(file, "METALGLDRV_RENDER_SCALE=0.75\n");
        new Bootstrap(dir, id -> false).run();
        require(SDL_Init(SDL_INIT_VIDEO));
        require(SDL_GL_LoadLibrary((String) null));
        require(SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3));
        require(SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3));
        require(SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE));
        require(SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG));
        long window = SDL_CreateWindow("metalgldrv test", 320, 240, SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
        require(window != 0);
        long context = SDL_GL_CreateContext(window);
        require(context != 0);
        require(SDL_GL_MakeCurrent(window, context));
        require(SDL_GL_SetSwapInterval(0));
        GL.createCapabilities();
        if (!glGetString(GL_VERSION).contains("metalgldrv")) throw new AssertionError("Driver did not activate");
        var options = new VideoOptions(file);
        for (int mode : new int[]{1, 0, 1, 3, 2, 0, 1, 0}) {
            for (var option : VideoOptions.GROUPS.get(0).entries()) {
                switch (option.key()) {
                    case "PRESENTATION", "COLORSPACE" -> options.change(option, mode);
                    case "USE_METALFX" -> options.change(option, mode % 2);
                }
            }
            options.save();
            require(LiveSettings.update("PRESENTATION", -1) == mode);
            require(LiveSettings.update("COLORSPACE", -1) == mode);
            require(LiveSettings.update("USE_METALFX", -1) == mode % 2);
            for (int i = 0; i < 12; i++) {
                glClearColor(mode / 3f, i / 12f, 0, 1);
                glClear(GL_COLOR_BUFFER_BIT);
                require(SDL_GL_SwapWindow(window));
                require(glGetError() == GL_NO_ERROR);
            }
        }
        glFinish();
        require(SDL_GL_DestroyContext(context));
        SDL_DestroyWindow(window);
        SDL_Quit();
        System.out.println("PASS (live SDL presentation, color space and MetalFX)");
    }
}
