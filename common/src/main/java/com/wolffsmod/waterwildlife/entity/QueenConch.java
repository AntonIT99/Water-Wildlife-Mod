package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Queen conch, Große Fechterschnecke, lambi. Grazes on the seagrass meadows of the Caribbean and moves in leaps. */
public class QueenConch extends WildWalker
{
    public QueenConch(EntityType<? extends QueenConch> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.QUEEN_CONCH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.queen_conch.";
    }
}
