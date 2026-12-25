package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Shi drum, Bartumber, ombrine. A big croaker with wavy golden lines and a stub of a barbel. */
public class ShiDrum extends WildFish
{
    public ShiDrum(EntityType<? extends ShiDrum> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SHI_DRUM;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.shi_drum.";
    }
}
