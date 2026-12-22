package com.wolffsmod.waterwildlife.registry;

import com.wolffsmod.waterwildlife.entity.PrototypeFish;
import com.wolffsmod.waterwildlife.platform.EntityRegistry;
import com.wolffsmod.waterwildlife.platform.PlatformEnvironment;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.MobCategory;
import net.minecraft.world.entity.ai.attributes.AttributeSupplier;

import java.util.function.BiConsumer;
import java.util.function.Supplier;

/** Every creature of the mod. A species is added here once, for both versions. */
public final class WildlifeEntities
{
    /** Null outside development: the prototype proves the model pipeline and must never ship. */
    public static final Supplier<EntityType<PrototypeFish>> PROTOTYPE_FISH = PlatformEnvironment.isDevelopment()
        ? EntityRegistry.register("prototype_fish", () -> EntityType.Builder.of(PrototypeFish::new, MobCategory.WATER_AMBIENT).sized(0.3F, 0.2F).build("prototype_fish"))
        : null;

    private WildlifeEntities()
    {}

    /** Loads this class, which queues the registrations above. */
    public static void initialize()
    {}

    public static void registerAttributes(BiConsumer<EntityType<? extends LivingEntity>, AttributeSupplier> sink)
    {
        if (PROTOTYPE_FISH != null)
            sink.accept(PROTOTYPE_FISH.get(), PrototypeFish.createAttributes().build());
    }
}
