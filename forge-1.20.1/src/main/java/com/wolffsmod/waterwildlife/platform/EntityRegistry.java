package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import net.minecraftforge.eventbus.api.IEventBus;
import net.minecraftforge.registries.DeferredRegister;

import net.minecraft.core.registries.Registries;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntityType;

import java.util.function.Supplier;

public final class EntityRegistry
{
    private static final DeferredRegister<EntityType<?>> ENTITIES = DeferredRegister.create(Registries.ENTITY_TYPE, WaterWildlife.MOD_ID);

    private EntityRegistry()
    {}

    public static <T extends Entity> Supplier<EntityType<T>> register(String name, Supplier<EntityType<T>> type)
    {
        return ENTITIES.register(name, type);
    }

    static void attach(IEventBus modBus)
    {
        ENTITIES.register(modBus);
    }
}
