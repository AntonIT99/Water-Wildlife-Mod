package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** French angelfish, Franzosen-Kaiserfisch, poisson-ange français. Pairs keep together for good over Atlantic reefs. */
public class FrenchAngelfish extends WildFish
{
    public FrenchAngelfish(EntityType<? extends FrenchAngelfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FRENCH_ANGELFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.french_angelfish.";
    }
}
