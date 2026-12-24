package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Goblin shark, Koboldhai, requin-lutin. Its jaws shoot forward out of the head. */
public class GoblinShark extends WildFish
{
    public GoblinShark(EntityType<? extends GoblinShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GOBLIN_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.goblin_shark.";
    }
}
