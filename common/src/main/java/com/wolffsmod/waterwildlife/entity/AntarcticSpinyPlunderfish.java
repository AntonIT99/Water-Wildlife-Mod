package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Antarctic spiny plunderfish, Antarktischer Stachel-Plünderfisch, harpagifer antarctique. Hides under stones in the shallows. */
public class AntarcticSpinyPlunderfish extends WildFish
{
    public AntarcticSpinyPlunderfish(EntityType<? extends AntarcticSpinyPlunderfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ANTARCTIC_SPINY_PLUNDERFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.antarctic_spiny_plunderfish.";
    }
}
