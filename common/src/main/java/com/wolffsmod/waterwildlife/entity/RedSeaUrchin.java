package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Red sea urchin, Roter Seeigel, oursin rouge du Pacifique. The largest urchin of the kelp forests. */
public class RedSeaUrchin extends WildWalker
{
    public RedSeaUrchin(EntityType<? extends RedSeaUrchin> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RED_SEA_URCHIN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.red_sea_urchin.";
    }
}
