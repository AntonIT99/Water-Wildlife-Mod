package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pouting or bib, Franzosendorsch, tacaud. A deep, banded cod that gathers at wrecks and under overhangs. */
public class Pouting extends WildFish
{
    public Pouting(EntityType<? extends Pouting> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.POUTING;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pouting.";
    }
}
