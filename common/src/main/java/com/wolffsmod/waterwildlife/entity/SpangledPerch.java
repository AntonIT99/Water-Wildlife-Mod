package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Spangled perch, Gesprenkelter Tigerbarsch, perche pailletée. Turns up in wheel ruts after rain in the desert. */
public class SpangledPerch extends WildFish
{
    public SpangledPerch(EntityType<? extends SpangledPerch> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SPANGLED_PERCH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.spangled_perch.";
    }
}
