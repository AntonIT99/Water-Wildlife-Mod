package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Antarctic sea star, Antarktischer Seestern, étoile de mer antarctique. Gathers wherever something has died. */
public class AntarcticSeaStar extends WildWalker
{
    public AntarcticSeaStar(EntityType<? extends AntarcticSeaStar> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ANTARCTIC_SEA_STAR;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.antarctic_sea_star.";
    }
}
