package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pnar mahseer, Pnar-Mahseer, mahseer pnar. The largest cave fish of the world, named after the people who live above it. */
public class PnarMahseer extends WildFish
{
    public PnarMahseer(EntityType<? extends PnarMahseer> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PNAR_MAHSEER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pnar_mahseer.";
    }
}
