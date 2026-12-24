package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Antarctic sea urchin, Antarktischer Seeigel, oursin antarctique. Carries algae and stones on its spines. */
public class AntarcticSeaUrchin extends WildWalker
{
    public AntarcticSeaUrchin(EntityType<? extends AntarcticSeaUrchin> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ANTARCTIC_SEA_URCHIN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.antarctic_sea_urchin.";
    }
}
