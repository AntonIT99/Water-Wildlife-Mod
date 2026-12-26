package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Fuegian Sprat, Feuerland-Sprotte, Sprat de la Terre de Feu. */
public class FuegianSprat extends WildFish
{
    public FuegianSprat(EntityType<? extends FuegianSprat> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FUEGIAN_SPRAT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.fuegian_sprat.";
    }
}
