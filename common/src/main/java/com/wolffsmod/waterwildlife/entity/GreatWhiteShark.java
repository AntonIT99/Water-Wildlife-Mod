package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Great white shark, Weißer Hai, grand requin blanc. Never stops swimming, and looks at a diver before it moves on. */
public class GreatWhiteShark extends WildFish
{
    public GreatWhiteShark(EntityType<? extends GreatWhiteShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GREAT_WHITE_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.great_white_shark.";
    }
}
