package com.wolffsmod.waterwildlife.registry;

import com.wolffsmod.waterwildlife.entity.EuropeanPerch;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.platform.EntityRegistry;
import com.wolffsmod.waterwildlife.world.OpenWater;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.MobCategory;
import net.minecraft.world.entity.SpawnPlacements;
import net.minecraft.world.entity.ai.attributes.AttributeSupplier;

import java.util.function.BiConsumer;
import java.util.function.Supplier;

/** Every creature of the mod. A species is added here once, for both versions. */
public final class WildlifeEntities
{
    /** Hitboxes are for the length the model was built at; each fish scales its own. */
    public static final Supplier<EntityType<EuropeanPerch>> EUROPEAN_PERCH = fish("european_perch", EuropeanPerch::new, 0.16F, 0.09F);

    private WildlifeEntities()
    {}

    /** Loads this class, which queues the registrations above. */
    public static void initialize()
    {}

    private static <T extends WildFish> Supplier<EntityType<T>> fish(String name, EntityType.EntityFactory<T> factory, float width, float height)
    {
        return EntityRegistry.register(name, () -> EntityType.Builder.of(factory, MobCategory.WATER_AMBIENT).sized(width, height).clientTrackingRange(4).build(name));
    }

    public static void registerAttributes(BiConsumer<EntityType<? extends LivingEntity>, AttributeSupplier> sink)
    {
        sink.accept(EUROPEAN_PERCH.get(), WildFish.createAttributes().build());
    }

    public static void registerSpawnPlacements(WaterPlacementSink sink)
    {
        sink.register(EUROPEAN_PERCH.get(), OpenWater::canSpawn);
    }

    /** Registers where a creature may spawn, once it is certain that the place is in water. */
    @FunctionalInterface
    public interface WaterPlacementSink
    {
        <T extends Mob> void register(EntityType<T> type, SpawnPlacements.SpawnPredicate<T> rule);
    }
}
