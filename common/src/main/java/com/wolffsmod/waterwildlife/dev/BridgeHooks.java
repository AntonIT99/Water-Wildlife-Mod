package com.wolffsmod.waterwildlife.dev;

import com.mojang.blaze3d.platform.InputConstants;
import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import com.wolffsmod.waterwildlife.world.VanillaFish;
import com.wolffsmod.waterwildlife.world.WildlifeSpawner;
import dev.testbridge.api.StateBuilder;
import dev.testbridge.api.TestBridge;

import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.screens.inventory.CreativeModeInventoryScreen;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.ai.control.MoveControl;
import net.minecraft.world.entity.ai.goal.WrappedGoal;

import java.util.Comparator;
import java.util.List;
import java.util.Map;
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
            state.put("disableVanillaFish", WildlifeConfig.disableVanillaFish());
            state.object("creatures", creatures -> count().forEach((type, amount) -> creatures.put(type, (long) amount)));
            state.array("fish", fish -> nearestFish().forEach(one -> fish.object(entry -> describe(one, entry))));
            state.object("waters", BridgeHooks::describeWaters);
        });
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".creative_search", (request, result) -> searchCreativeInventory(request.require("text"), result));
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".language", (request, result) -> switchLanguage(request.require("code"), result));
        TestBridge.registerAction(WaterWildlife.MOD_ID + ".hitboxes",
            (request, result) -> Minecraft.getInstance().getEntityRenderDispatcher().setRenderHitBoxes(Boolean.parseBoolean(request.require("shown"))));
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
        waters.put("landTemperature", report.landTemperature()).put("seaTemperature", report.seaTemperature()).put("spawnerMicros", report.averageMicros());
        waters.object("community", community -> report.community().forEach(community::put));
        waters.object("belongs", belongs -> report.belongs().forEach((species, amount) -> belongs.put(species, (long) amount)));
        waters.object("limits", limits -> report.limits().forEach((species, amount) -> limits.put(species, (long) amount)));
        waters.object("counts", counts -> report.counts().forEach((species, amount) -> counts.put(species, (long) amount)));
    }

    private static List<WildFish> nearestFish()
    {
        Minecraft minecraft = Minecraft.getInstance();
        if (minecraft.level == null || minecraft.player == null)
            return List.of();
        return StreamSupport.stream(minecraft.level.entitiesForRendering().spliterator(), false).filter(WildFish.class::isInstance).map(WildFish.class::cast)
            .sorted(Comparator.comparingDouble(minecraft.player::distanceToSqr)).limit(MAX_FISH).toList();
    }

    private static void describe(WildFish fish, StateBuilder entry)
    {
        entry.put("id", fish.getId()).put("species", EntityType.getKey(fish.getType()).toString()).put("lengthCm", fish.length()).put("health", fish.getHealth()).put("hitboxWidth", fish.getBbWidth());
        entry.putVector("position", fish.getX(), fish.getY(), fish.getZ());
        entry.put("bodyLengthsPerSecond", fish.visibleSpeed()).put("tilt", fish.getXRot()).put("animation", fish.currentAnimation());
        describeBehaviour(fish, entry);
    }

    /** What the fish is up to, which only the server knows. In a single player world it is in reach. */
    private static void describeBehaviour(WildFish fish, StateBuilder entry)
    {
        MinecraftServer server = Minecraft.getInstance().getSingleplayerServer();
        ServerLevel level = server == null ? null : server.getLevel(fish.level().dimension());
        if (level == null || !(level.getEntity(fish.getId()) instanceof WildFish thinking))
            return;
        DamageSource damage = thinking.getLastDamageSource();
        entry.put("lastDamage", damage == null ? "" : damage.getMsgId());
        entry.put("sated", thinking.satedTicks()).put("strikes", thinking.strikes()).put("catches", thinking.catches()).put("caught", thinking.isCaught());
        entry.put("mouthOpen", fish.isMouthOpen());
        MoveControl control = thinking.getMoveControl();
        entry.put("goal", thinking.goalSelector.getAvailableGoals().stream().filter(WrappedGoal::isRunning).map(goal -> goal.getGoal().getClass().getSimpleName()).collect(Collectors.joining(", ")));
        entry.put("leads", thinking.hasFollowers()).put("hasPath", !thinking.getNavigation().isDone()).put("hasTarget", control.hasWanted());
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
            if (id.getNamespace().equals(WaterWildlife.MOD_ID) || VanillaFish.types().contains(entity.getType()))
                counts.merge(id.toString(), 1, Integer::sum);
        }
        return counts;
    }
}
