package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Yellow catfish, Gelber Stachelwels, poisson-chat jaune. The male guards eggs and young in a hole in the clay. */
public class YellowCatfish extends WildFish
{
    public YellowCatfish(EntityType<? extends YellowCatfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.YELLOW_CATFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.yellow_catfish.";
    }
}
