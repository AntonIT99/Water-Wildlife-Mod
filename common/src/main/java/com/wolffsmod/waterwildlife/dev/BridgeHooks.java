package com.wolffsmod.waterwildlife.dev;

import com.mojang.blaze3d.platform.InputConstants;
import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.aquarium.AquariumBlock;
import com.wolffsmod.waterwildlife.aquarium.AquariumEntity;
import com.wolffsmod.waterwildlife.aquarium.Aquariums;
import com.wolffsmod.waterwildlife.client.guide.GuideExport;
import com.wolffsmod.waterwildlife.client.guide.GuideScreen;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.fishing.Angling;
import com.wolffsmod.waterwildlife.fishing.Bait;
import com.wolffsmod.waterwildlife.guide.Journal;
import com.wolffsmod.waterwildlife.platform.PagedScreen;
import com.wolffsmod.waterwildlife.platform.StackData;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;
import com.wolffsmod.waterwildlife.world.VanillaAquatic;
import com.wolffsmod.waterwildlife.world.WildlifeSpawner;
import dev.testbridge.api.ArrayBuilder;
import dev.testbridge.api.StateBuilder;
import dev.testbridge.api.TestBridge;
import org.lwjgl.PointerBuffer;
import org.lwjgl.glfw.GLFW;
import org.lwjgl.glfw.GLFWVidMode;

import net.minecraft.client.CameraType;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Options;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.screens.PauseScreen;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.inventory.CreativeModeInventoryScreen;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.ai.control.MoveControl;
import net.minecraft.world.entity.ai.goal.WrappedGoal;
import net.minecraft.world.entity.projectile.FishingHook;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.EntityHitResult;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.UUID;
import java.util.stream.Collectors;
import java.util.stream.StreamSupport;

/**
 * What this mod reports to the Test Bridge. The only class that mentions the bridge, so it may be
 * loaded only after checking that the bridge is present.
 */
public final class BridgeHooks
{
    private static final int MAX_FISH = 40;

    private BridgeHooks()
    {}

    public static void register()
    {
        TestBridge.registerStateSource(WaterWildlife.MOD_ID, state ->
        {
            state.put("disableAllOtherAquaticSpawns", WildlifeConfig.disableAllOtherAquaticSpawns());
            state.array("disabledVanilla", disabled -> Arrays.stream(VanillaAquatic.values()).filter(WildlifeConfig::disablesVanilla).forEach(one -> disabled.add(one.id())));
            state.array("carried", BridgeHooks::describeInventory);
            state.object("bobber", BridgeHooks::describeBobber);
            state.object("creatures", creatures -> count().forEach((type, amount) -> creatures.put(type, (long) amount)));
            state.array("fish", fish -> nearestFish().forEach(one -> fish.object(entry -> describe(one, entry))));
            state.object("waters", BridgeHooks::describeWaters);
        });
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".creative_search", (request, result) -> searchCreativeInventory(request.require("text"), result));
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".use_item", (request, result) -> useItem());
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".tooltip", (request, result) -> Minecraft.getInstance().setScreen(new TooltipScreen(Minecraft.getInstance().player.getMainHandItem())));
        // The bridge itself clicks only in containers. These two lead to the mod list.
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".pause_menu", (request, result) -> Minecraft.getInstance().setScreen(new PauseScreen(true)));
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".click_screen", (request, result) -> clickScreen(Double.parseDouble(request.require("x")), Double.parseDouble(request.require("y"))));
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".drag_screen", (request, result) -> dragScreen(Double.parseDouble(request.require("x")), Double.parseDouble(request.require("y")),
            Double.parseDouble(request.require("across")), Double.parseDouble(request.require("down")), Integer.parseInt(request.require("button"))));
        // The bridge's own input does not reach a text field or the wheel.
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".type_screen", (request, result) -> request.require("text").chars().forEach(letter -> openScreen().charTyped((char) letter, 0)));
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".press_key",
            (request, result) -> openScreen().keyPressed(Integer.parseInt(request.require("key")), 0, Integer.parseInt(request.require("modifiers"))));
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".scroll_screen", (request, result) -> ((PagedScreen) openScreen()).scrolled(Double.parseDouble(request.require("amount"))));
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".close_screen", (request, result) -> clearView());
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".hover_screen",
            (request, result) -> Minecraft.getInstance().setScreen(new HoveredScreen(Minecraft.getInstance().screen, Integer.parseInt(request.require("x")), Integer.parseInt(request.require("y")))));
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".language", (request, result) -> switchLanguage(request.require("code"), result));
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".guide", (request, result) -> openGuide(request.require("species"), Double.parseDouble(request.require("length"))));
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".export_guide", (request, result) -> exportGuide(Path.of(request.require("file"))));
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".aquarium", (request, result) -> buildAquarium(request.require("block"), request.require("from"), request.require("to"),
            Boolean.parseBoolean(request.require("filled")), request.require("ground"), request.require("decoration")));
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".camera",
            (request, result) -> Minecraft.getInstance().options.setCameraType(CameraType.valueOf(request.require("type").toUpperCase(Locale.ROOT))));
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".hold_keys", (request, result) -> holdKeys(request.require("keys")));
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".full_screen", (request, result) -> fillScreen(result));
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".hitboxes",
            (request, result) -> Minecraft.getInstance().getEntityRenderDispatcher().setRenderHitBoxes(Boolean.parseBoolean(request.require("shown"))));
    }

    /** Without a frame, as large as the screen with the most pixels. Unlike real full screen it stays so whatever is done on another screen, and photos of it are whole wherever it lies. */
    private static void fillScreen(StateBuilder result)
    {
        long window = Minecraft.getInstance().getWindow().getWindow();
        PointerBuffer monitors = GLFW.glfwGetMonitors();
        long largest = 0;
        int width = 0;
        int height = 0;
        for (int i = 0; monitors != null && i < monitors.limit(); i++)
        {
            GLFWVidMode mode = GLFW.glfwGetVideoMode(monitors.get(i));
            if (mode != null && mode.width() * mode.height() > width * height)
            {
                largest = monitors.get(i);
                width = mode.width();
                height = mode.height();
            }
        }
        int[] x = new int[1];
        int[] y = new int[1];
        GLFW.glfwGetMonitorPos(largest, x, y);
        GLFW.glfwRestoreWindow(window);
        GLFW.glfwSetWindowAttrib(window, GLFW.GLFW_DECORATED, GLFW.GLFW_FALSE);
        GLFW.glfwSetWindowMonitor(window, 0, x[0], y[0], width, height, GLFW.GLFW_DONT_CARE);
        GLFW.glfwFocusWindow(window);
        result.put("width", width);
        result.put("height", height);
    }

    /** Places a box of blocks one after another as a player would, joined with each other and with what is there. */
    private static void buildAquarium(String block, String from, String to, boolean filled, String ground, String decoration)
    {
        Minecraft minecraft = Minecraft.getInstance();
        MinecraftServer server = minecraft.getSingleplayerServer();
        if (server == null || minecraft.player == null)
            throw new IllegalStateException("No player; load a world first");
        ServerLevel level = server.getLevel(minecraft.player.level().dimension());
        server.submit(() ->
        {
            AquariumBlock kind = (AquariumBlock) BuiltInRegistries.BLOCK.get(WaterWildlife.id(block));
            for (BlockPos pos : BlockPos.betweenClosed(pos(from), pos(to)))
            {
                level.setBlockAndUpdate(pos, kind.joinedTo(level, pos));
                if (level.getBlockEntity(pos) instanceof AquariumEntity content)
                {
                    boolean isBottom = !AquariumBlock.isJoined(level.getBlockState(pos), Direction.DOWN);
                    content.setGround(isBottom ? stateOf(ground) : Blocks.AIR.defaultBlockState());
                    content.setDecoration(isBottom ? stateOf(decoration) : Blocks.AIR.defaultBlockState());
                }
            }
            Aquariums.set(level, pos(from), AquariumBlock.FILLED, filled);
        }).join();
    }

    private static BlockPos pos(String text)
    {
        int[] parts = Arrays.stream(text.split(",")).mapToInt(Integer::parseInt).toArray();
        return new BlockPos(parts[0], parts[1], parts[2]);
    }

    private static BlockState stateOf(String block)
    {
        return BuiltInRegistries.BLOCK.get(ResourceLocation.tryParse(block)).defaultBlockState();
    }

    /** For a picture: without screen, chat and notes on new recipes. The log keeps what the chat said. */
    private static void clearView()
    {
        Minecraft minecraft = Minecraft.getInstance();
        minecraft.setScreen(null);
        minecraft.gui.getChat().clearMessages(false);
        minecraft.getToasts().clear();
    }

    /** As a right click does. The bridge's own input knows only blocks and buttons, but a rod is cast into the air and a bucket used on a fish. */
    private static void useItem()
    {
        Minecraft minecraft = Minecraft.getInstance();
        if (minecraft.player == null || minecraft.gameMode == null)
            throw new IllegalStateException("No player; load a world first");
        if (minecraft.hitResult instanceof EntityHitResult aimed && minecraft.gameMode.interact(minecraft.player, aimed.getEntity(), InteractionHand.MAIN_HAND).consumesAction())
            return;
        minecraft.gameMode.useItem(minecraft.player, InteractionHand.MAIN_HAND);
    }

    /** Those of forward, sprint, jump, sneak and use that are named stay down until the next call. An empty list lets go of all. */
    private static void holdKeys(String names)
    {
        Options options = Minecraft.getInstance().options;
        Set<String> held = Set.of(names.split(","));
        options.keyUp.setDown(held.contains("forward"));
        options.keySprint.setDown(held.contains("sprint"));
        options.keyJump.setDown(held.contains("jump"));
        options.keyShift.setDown(held.contains("sneak"));
        options.keyUse.setDown(held.contains("use"));
    }

    private static Screen openScreen()
    {
        Screen screen = Minecraft.getInstance().screen;
        if (screen == null)
            throw new IllegalStateException("No screen is open");
        return screen;
    }

    /** Left-clicks on any open screen, in GUI coordinates. */
    private static void clickScreen(double x, double y)
    {
        Screen screen = openScreen();
        screen.mouseClicked(x, y, InputConstants.MOUSE_BUTTON_LEFT);
        screen.mouseReleased(x, y, InputConstants.MOUSE_BUTTON_LEFT);
    }

    /** Holds a mouse button, 0 for the left one, and moves the pointer by so much. */
    private static void dragScreen(double x, double y, double across, double down, int button)
    {
        Screen screen = openScreen();
        screen.mouseClicked(x, y, button);
        screen.mouseDragged(x + across, y + down, button, across, down);
        screen.mouseReleased(x + across, y + down, button);
    }

    /** The pages of one species as if the player had caught one of this length, or never seen one for 0. The player's own journal stays as it is. */
    /** For {@code tools/browser_guide.py}. */
    private static void exportGuide(Path file)
    {
        try
        {
            Files.writeString(file, GuideExport.of(WildlifeEntities.species()).toString());
        }
        catch (IOException e)
        {
            throw new UncheckedIOException(e);
        }
    }

    private static void openGuide(String id, double length)
    {
        WildSpecies species = WildlifeEntities.species().stream().filter(one -> one.id().equals(id)).findAny().orElseThrow(() -> new IllegalArgumentException("No species " + id));
        Journal journal = new Journal();
        if (length > 0.0)
            journal.land(id, length, 12L);
        Minecraft.getInstance().setScreen(new GuideScreen(journal, Map.of(), species));
    }

    /** Shows the open screen as if the pointer were at a place, without moving the real one. */
    private static final class HoveredScreen extends Screen
    {
        private final Screen shown;
        private final int x;
        private final int y;

        private HoveredScreen(Screen shown, int x, int y)
        {
            super(shown.getTitle());
            this.shown = shown;
            this.x = x;
            this.y = y;
        }

        @Override
        public void render(GuiGraphics graphics, int mouseX, int mouseY, float partialTick)
        {
            this.shown.render(graphics, this.x, this.y, partialTick);
        }
    }

    /** Shows what the player holds together with its tooltip, for which a mouse would have to hover over it. */
    private static final class TooltipScreen extends Screen
    {
        private final ItemStack stack;

        private TooltipScreen(ItemStack stack)
        {
            super(stack.getHoverName());
            this.stack = stack;
        }

        @Override
        public void render(GuiGraphics graphics, int mouseX, int mouseY, float partialTick)
        {
            graphics.renderItem(this.stack, this.width / 2 - 24, this.height / 2 - 8);
            graphics.renderTooltip(this.font, this.stack, this.width / 2 - 8, this.height / 2);
        }
    }

    /** Everything the player carries, with the length of each fish. */
    private static void describeInventory(ArrayBuilder items)
    {
        LocalPlayer player = Minecraft.getInstance().player;
        if (player == null)
            return;
        for (int slot = 0; slot < player.getInventory().getContainerSize(); slot++)
        {
            ItemStack stack = player.getInventory().getItem(slot);
            if (!stack.isEmpty())
                items.add(BuiltInRegistries.ITEM.getKey(stack.getItem()) + " x" + stack.getCount() + (StackData.length(stack) > 0 ? " of " + StackData.length(stack) + " cm" : ""));
        }
    }

    /** Types into the creative inventory's own search, and leaves it open for a screenshot. */
    private static void searchCreativeInventory(String text, StateBuilder result)
    {
        Minecraft minecraft = Minecraft.getInstance();
        LocalPlayer player = minecraft.player;
        if (player == null)
            throw new IllegalStateException("No player; load a world first");
        CreativeModeInventoryScreen screen = new CreativeModeInventoryScreen(player, player.connection.enabledFeatures(), false);
        minecraft.setScreen(screen);
        // The chat key changes to the search tab; vanilla ignores typing until it is released again.
        InputConstants.Key search = minecraft.options.keyChat.getDefaultKey();
        screen.keyPressed(search.getValue(), 0, 0);
        screen.keyReleased(search.getValue(), 0, 0);
        text.chars().forEach(character -> screen.charTyped((char) character, 0));
        result.array("found", found -> screen.getMenu().items.forEach(stack -> found.add(stack.getHoverName().getString())));
    }

    private static void switchLanguage(String code, StateBuilder result)
    {
        Minecraft minecraft = Minecraft.getInstance();
        minecraft.options.languageCode = code;
        minecraft.getLanguageManager().setSelected(code);
        minecraft.reloadResourcePacks();
        result.put("language", code);
    }

    private static void describeBobber(StateBuilder bobber)
    {
        MinecraftServer server = Minecraft.getInstance().getSingleplayerServer();
        if (server == null || Minecraft.getInstance().player == null)
            return;
        UUID id = Minecraft.getInstance().player.getUUID();
        server.submit(() ->
        {
            ServerPlayer player = server.getPlayerList().getPlayer(id);
            FishingHook hook = player == null ? null : player.fishing;
            Bait bait = hook == null ? null : Angling.of(hook);
            if (bait != null)
                bobber.putVector("position", hook.getX(), hook.getY(), hook.getZ()).put("bait", bait.toString()).put("nibble", hook.nibble);
        }).join();
    }

    /** What the spawner thinks of the player's surroundings. Asked on the server's thread, which owns the world. */
    private static void describeWaters(StateBuilder waters)
    {
        Minecraft minecraft = Minecraft.getInstance();
        MinecraftServer server = minecraft.getSingleplayerServer();
        if (server == null || minecraft.player == null)
            return;
        UUID id = minecraft.player.getUUID();
        WildlifeSpawner.Report report = server.submit(() ->
        {
            ServerPlayer player = server.getPlayerList().getPlayer(id);
            return player == null ? null : WildlifeSpawner.of(player.serverLevel()).report(player.serverLevel(), player);
        }).join();
        if (report == null)
            return;
        waters.object("area", areas -> report.areas().forEach((kind, area) -> areas.put(kind.name(), area)));
        waters.object("realms", realms -> report.realms().forEach((kind, from) -> realms.put(kind.name(), from.toString())));
        waters.put("landTemperature", report.landTemperature()).put("seaTemperature", report.seaTemperature()).put("areaSize", report.areaSize()).put("spawnerMicros", report.averageMicros());
        waters.object("community", community -> report.community().forEach(community::put));
        waters.object("belongs", belongs -> report.belongs().forEach((species, amount) -> belongs.put(species, (long) amount)));
        waters.object("levels", levels -> report.levels().forEach(levels::put));
        waters.object("limits", limits -> report.limits().forEach((species, amount) -> limits.put(species, (long) amount)));
        waters.object("counts", counts -> report.counts().forEach((species, amount) -> counts.put(species, (long) amount)));
    }

    private static List<WildAnimal> nearestFish()
    {
        Minecraft minecraft = Minecraft.getInstance();
        if (minecraft.level == null || minecraft.player == null)
            return List.of();
        return StreamSupport.stream(minecraft.level.entitiesForRendering().spliterator(), false).filter(WildAnimal.class::isInstance).map(WildAnimal.class::cast)
            .sorted(Comparator.comparingDouble(minecraft.player::distanceToSqr)).limit(MAX_FISH).toList();
    }

    private static void describe(WildAnimal fish, StateBuilder entry)
    {
        entry.put("id", fish.getId()).put("species", EntityType.getKey(fish.getType()).toString()).put("lengthCm", fish.length()).put("health", fish.getHealth()).put("hitboxWidth", fish.getBbWidth());
        entry.putVector("position", fish.getX(), fish.getY(), fish.getZ());
        entry.put("bodyLengthsPerSecond", fish.visibleSpeed()).put("tilt", fish.getXRot()).put("animation", fish.currentAnimation());
        describeBehaviour(fish, entry);
    }

    /** What the fish is up to, which only the server knows. In a single player world it is in reach. */
    private static void describeBehaviour(WildAnimal fish, StateBuilder entry)
    {
        MinecraftServer server = Minecraft.getInstance().getSingleplayerServer();
        ServerLevel level = server == null ? null : server.getLevel(fish.level().dimension());
        if (level == null || !(level.getEntity(fish.getId()) instanceof WildAnimal thinking))
            return;
        DamageSource damage = thinking.getLastDamageSource();
        entry.put("lastDamage", damage == null ? "" : damage.getMsgId());
        entry.put("sated", thinking.satedTicks()).put("strikes", thinking.strikes()).put("catches", thinking.catches()).put("caught", thinking.isCaught());
        entry.put("mouthOpen", fish.isMouthOpen());
        MoveControl control = thinking.getMoveControl();
        entry.put("goal", thinking.goalSelector.getAvailableGoals().stream().filter(WrappedGoal::isRunning).map(goal -> goal.getGoal().getClass().getSimpleName()).collect(Collectors.joining(", ")));
        entry.put("leads", thinking instanceof WildFish leader && leader.hasFollowers()).put("hasPath", !thinking.getNavigation().isDone()).put("hasTarget", control.hasWanted());
        entry.putVector("target", control.getWantedX(), control.getWantedY(), control.getWantedZ()).put("thrust", thinking.getSpeed());
    }

    /** This mod's creatures and vanilla's fish that the client currently knows of, by type. */
    private static Map<String, Integer> count()
    {
        Map<String, Integer> counts = new TreeMap<>();
        if (Minecraft.getInstance().level == null)
            return counts;
        for (Entity entity : Minecraft.getInstance().level.entitiesForRendering())
        {
            var id = BuiltInRegistries.ENTITY_TYPE.getKey(entity.getType());
            if (id.getNamespace().equals(WaterWildlife.MOD_ID) || VanillaAquatic.of(entity.getType()) != null)
                counts.merge(id.toString(), 1, Integer::sum);
        }
        return counts;
    }
}
