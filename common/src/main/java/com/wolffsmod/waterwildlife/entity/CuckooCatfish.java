package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Cuckoo catfish, Kuckuckswels, poisson-chat coucou. Lets cichlids carry its eggs in their mouths. */
public class CuckooCatfish extends WildFish
{
    public CuckooCatfish(EntityType<? extends CuckooCatfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CUCKOO_CATFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.cuckoo_catfish.";
    }
}
