package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Mauve stinger, Leuchtqualle, pélagie. Rises to the surface at night, and its sting burns for days. */
public class MauveStinger extends WildJellyfish
{
    public MauveStinger(EntityType<? extends MauveStinger> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MAUVE_STINGER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.mauve_stinger.";
    }
}
