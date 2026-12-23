package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Humpback anglerfish, Buckliger Anglerfisch, baudroie abyssale de Johnson. Females fish with a light, males are dwarfs. */
public class HumpbackAnglerfish extends WildFish
{
    public HumpbackAnglerfish(EntityType<? extends HumpbackAnglerfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.HUMPBACK_ANGLERFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.humpback_anglerfish.";
    }
}
